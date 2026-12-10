// test/unit/test_cohort_coord.cpp
//
// The coordinator of a distributed run (src/cohort_coord.h): which rank aligns
// which batch, where each batch's output goes, and when the run is over.
//
// Most of this file is a simulator. Ranks ask for batches, align them for a
// random time (in or out of order), report lengths, and carry out placements;
// the scanner finds batches faster or slower than the ranks align them. A
// rank's request and its done report reach the coordinator at once; the
// root's actions for a rank, and a rank's fragments, written reports and text
// for the root, are delivered at random times, in order between any two
// processes (as MPI delivers them) and in any order across them. Delivering
// requests and done reports at once only lets them overtake a rank's earlier
// written report, which explores more orders than MPI allows, not fewer.
// The oracle is independent of the code under test: the expected output
// is the header followed by every batch's text in batch order, built in
// memory, and each action is checked against what the simulator itself knows
// (which lengths have been reported, which batches are written, which ranks
// are waiting) at the moment the action is popped, and after every event that
// nothing the coordinator could already do (an answer, a placement) is held back.

#include "doctest/doctest.h"
#include "../../src/cohort_coord.h"
#include "../../src/offset_writer.h"
#include "run_in_child.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <deque>
#include <random>
#include <signal.h>
#include <string>
#include <sys/wait.h>
#include <vector>

namespace {

const char *const WARN_R2_SHORT = "the 2nd file has fewer sequences.";
const char *const WARN_R1_SHORT = "the 1st file has fewer sequences.";
const char *const SCAN_ERROR = "malformed FASTQ record or read/decode error in the 1st input (record 7)";

// The bytes of batch `index`'s text (or of the header, index -1): a function of
// the index and the position, so a batch placed at a wrong offset or written
// from the wrong batch shows up in the output.
char text_byte(int64_t index, uint64_t pos)
{
    uint64_t x = (uint64_t)(index + 2) * 0x9e3779b97f4a7c15ULL + pos * 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 31;
    return (char)(' ' + x % 94);
}

std::string make_text(int64_t index, uint64_t len)
{
    std::string s((size_t)len, '\0');
    for (uint64_t i = 0; i < len; ++i) s[(size_t)i] = text_byte(index, i);
    return s;
}

// A batch descriptor as cohort_scan_next would give it, for batches that hold
// n_reads[k] reads; two inputs or one.
std::vector<cohort_desc_t> make_batches(const std::vector<int32_t> &n_reads, bool two_inputs,
                                        bool last_flag, std::mt19937_64 &rng)
{
    std::vector<cohort_desc_t> v;
    int64_t first = 0;
    uint64_t at[2] = {0, 0};
    for (size_t k = 0; k < n_reads.size(); ++k) {
        cohort_desc_t d;
        memset(&d, 0, sizeof d);
        d.index = (int64_t)k;
        d.first_read = first;
        d.n_reads = n_reads[k];
        d.n_bases = (int64_t)n_reads[k] * 150;
        for (int i = 0; i < (two_inputs ? 2 : 1); ++i) {
            d.ubeg[i] = at[i];
            at[i] += 1 + rng() % 5000;
            d.uend[i] = at[i];
        }
        d.first_name_hash = rng();
        d.last_name_hash = rng();
        d.last = (last_flag && k + 1 == n_reads.size()) ? 1 : 0;
        first += n_reads[k];
        v.push_back(d);
    }
    return v;
}

bool same_desc(const cohort_desc_t &a, const cohort_desc_t &b)
{
    return a.index == b.index && a.first_read == b.first_read && a.n_reads == b.n_reads &&
           a.n_bases == b.n_bases && a.ubeg[0] == b.ubeg[0] && a.ubeg[1] == b.ubeg[1] &&
           a.uend[0] == b.uend[0] && a.uend[1] == b.uend[1] &&
           a.first_name_hash == b.first_name_hash && a.last_name_hash == b.last_name_hash &&
           a.last == b.last;
}

cohort_desc_t zero_desc()
{
    cohort_desc_t d;
    memset(&d, 0, sizeof d);
    return d;
}

// The action kinds sent to a rank (the others are for the root, rank -1).
bool for_a_rank(coord_action_kind k)
{
    return k == CA_ASSIGN || k == CA_NO_MORE || k == CA_PLACE || k == CA_SEND_TEXT;
}

// The fields cohort_coord.h documents as unused by an action's kind hold their
// defaults: rank -1 for the root's actions, index -1, offset and len 0, d zero,
// message empty. The text of the first field that does not, or empty.
std::string bad_defaults(const coord_action_t &a)
{
    const bool has_index = a.kind == CA_ASSIGN || a.kind == CA_PLACE || a.kind == CA_SEND_TEXT;
    const bool has_place = a.kind == CA_PLACE || a.kind == CA_SEND_TEXT;
    const bool has_message = a.kind == CA_WARN || a.kind == CA_FAIL;
    const std::string kind = "action kind " + std::to_string((int)a.kind);
    if (!for_a_rank(a.kind) && a.rank != -1) return kind + ": rank is not -1";
    if (!has_index && a.index != -1) return kind + ": index is not -1";
    if (!has_place && (a.offset != 0 || a.len != 0)) return kind + ": offset or len is not 0";
    if (a.kind != CA_ASSIGN && !same_desc(a.d, zero_desc())) return kind + ": d is not zero";
    if (has_message == a.message.empty()) return kind + ": message is " + (has_message ? "empty" : "set");
    return std::string();
}

// One run to simulate.
struct scenario_t {
    int n_ranks = 1;
    bool file_mode = true;
    int window = 0;                    // 0: the default
    uint64_t header_len = 0;
    uint64_t block = 16;               // out_plan block size for file mode
    std::vector<cohort_desc_t> batches;
    std::vector<std::string> batch_warn;   // per batch; empty for none
    int end_status = 0;                // 0 or -2
    std::string end_msg;               // empty for NULL
    std::vector<uint64_t> lens;        // each batch's SAM text length
    int scan_weight = 5;
    std::vector<int> rank_weight, rank_depth;
    bool any_order = false;            // a rank may finish its batches out of order
};

// A message from a rank to the root. (A message from the root to a rank is
// the action itself.)
struct msg_t {
    enum kind_t { M_FRAGMENT, M_WRITTEN, M_TEXT } kind;
    int from;
    int64_t index;
    uint64_t offset, len;    // M_FRAGMENT: file range; M_TEXT: stream offset and length
};

msg_t rank_msg(msg_t::kind_t kind, int from, int64_t index, uint64_t offset, uint64_t len)
{
    msg_t m;
    m.kind = kind;
    m.from = from;
    m.index = index;
    m.offset = offset;
    m.len = len;
    return m;
}

struct sim_result_t {
    bool terminated = false;   // the event loop ran out of events within the step bound
    bool finish_seen = false;
    bool fail_seen = false;
    std::string fail_msg;
    std::vector<std::string> warns;
    std::string output;        // the file (file mode) or the stream (stream mode)
    int n_violations = 0;      // oracle checks that failed (each also reported by CHECK)
    // What the run exercised, so the random cases can show they are not vacuous.
    int n_out_of_order = 0;    // batches reported done before an earlier batch was
    int n_window_waits = 0;    // requests left waiting by the window with a batch found
    int n_zero_len = 0;        // batches with no text, placed or sent
    int n_idle_ranks = 0;      // ranks that were given no batch
    bool last_rule = false;    // a batch with `last` set was assigned
};

#define EXPECT(cond, what) do { if (!(cond)) violation(what); } while (0)

// The simulator. Every oracle check is a CHECK, counted in n_violations so the
// caller can stop at the first bad seed.
class simulator {
  public:
    explicit simulator(const scenario_t &s, uint64_t seed)
        : s_(s), rng_(seed), coord_(s.n_ranks, s.header_len, s.file_mode, s.window),
          ranks_((size_t)s.n_ranks), to_root_((size_t)s.n_ranks), no_more_sent_((size_t)s.n_ranks, 0)
    {
        const size_t nb = s.batches.size();
        assigned_.assign(nb, 0);
        owner_.assign(nb, -1);
        done_.assign(nb, false);
        issued_.assign(nb, 0);
        written_.assign(nb, false);
        expected_ = make_text(-1, s.header_len);
        offsets_.resize(nb);
        for (size_t k = 0; k < nb; ++k) {
            offsets_[k] = expected_.size();
            expected_ += make_text((int64_t)k, s.lens[k]);
        }
        file_.assign(expected_.size(), '\0');
        file_writer_.assign(expected_.size(), -2);   // -2: not written; -1: root; else rank
        file_body_.assign(expected_.size(), false);
        // The root writes the header before any batch.
        for (uint64_t i = 0; i < s.header_len; ++i) put_byte(i, expected_[(size_t)i], -1, false);
        if (!s.file_mode) stream_ = expected_.substr(0, (size_t)s.header_len);
        for (size_t k = 0; k < nb; ++k)
            if (!s.batch_warn[k].empty()) expected_warns_.push_back(s.batch_warn[k]);
        if (s.end_status == 0 && !s.end_msg.empty()) expected_warns_.push_back(s.end_msg);
    }

    sim_result_t run()
    {
        const long max_steps = 200000;
        long steps = 0;
        for (; steps < max_steps && !aborted_; ++steps) {
            if (!step()) break;
        }
        // No livelock: the run stops (no event can happen) within the bound.
        r_.terminated = steps < max_steps;
        if (!r_.terminated) violation("the run did not stop within " + std::to_string(max_steps) + " events");
        if (r_.n_violations == 0) finish_checks();
        return r_;
    }

  private:
    struct rank_sim_t {
        bool requesting = false;     // this rank sent a request and has had no answer
        bool no_more = false;        // it received CA_NO_MORE
        std::vector<int64_t> inflight;   // assigned, not finished
        std::deque<coord_action_t> inbox;   // from the root, in order
        std::vector<int64_t> got;    // indices assigned to it, in order received
    };

    // Record a failed oracle check (EXPECT builds the message only on failure).
    void violation(const std::string &what)
    {
        ++r_.n_violations;
        FAIL_CHECK(what);
    }

    void put_byte(uint64_t pos, char c, int writer, bool body)
    {
        if (pos >= file_.size()) {
            EXPECT(false, "a write past the end of the output, at " + std::to_string(pos));
            return;
        }
        EXPECT(file_writer_[(size_t)pos] == -2, "byte " + std::to_string(pos) + " written twice");
        file_[(size_t)pos] = c;
        file_writer_[(size_t)pos] = writer;
        file_body_[(size_t)pos] = body;
    }

    // Check an event was accepted and route the actions it queued. A rejected
    // event ends the run, as the driver would abort it.
    void call(int rc, const char *event)
    {
        if (rc != 0) {
            violation(std::string(event) + " returned -1: " + coord_.error());
            aborted_ = true;
            return;
        }
        drain_actions();
        if (!r_.fail_seen) check_prompt();
    }

    // Once an event's actions are drained, nothing the coordinator could do now
    // is left undone: no rank waits while a found batch is unassigned and inside
    // the window, or once the scan has ended with every batch assigned; and the
    // lowest batch not yet placed or sent is not one whose own and earlier
    // lengths are all known (in stream mode, while no text is asked for).
    void check_prompt()
    {
        const int64_t nb = (int64_t)s_.batches.size();
        const bool can_assign = n_assigned_ < n_found_ && n_assigned_ - lowest_unwritten() < effective_window();
        const bool can_end = scan_ended_ && n_assigned_ == nb;
        EXPECT(!(!waiting_.empty() && (can_assign || can_end)),
               "rank " + std::to_string(waiting_.empty() ? -1 : waiting_.front()) +
                   " left waiting with an answer due");
        int64_t k = 0;
        while (k < nb && issued_[(size_t)k]) ++k;
        if (k == nb || (!s_.file_mode && send_busy_)) return;
        bool known = true;
        for (int64_t j = 0; j <= k && known; ++j) known = done_[(size_t)j];
        EXPECT(!known, "batch " + std::to_string(k) + " not placed or sent although it could be");
    }

    // Lowest batch index not yet written, by the simulator's own count.
    int64_t lowest_unwritten() const
    {
        int64_t k = 0;
        while (k < (int64_t)written_.size() && written_[(size_t)k]) ++k;
        return k;
    }

    // The window, by the rule (2 * ranks + 2), not by asking the coordinator.
    int64_t effective_window() const
    {
        return s_.window == 0 ? 2 * (int64_t)s_.n_ranks + 2 : s_.window;
    }

    bool is_waiting(int rank) const
    {
        return std::find(waiting_.begin(), waiting_.end(), rank) != waiting_.end();
    }

    // An answer (CA_ASSIGN or CA_NO_MORE) goes to the rank that has waited
    // longest: requests are answered in the order they came.
    void answered(int rank, const char *what)
    {
        EXPECT(!waiting_.empty() && waiting_.front() == rank,
               std::string(what) + " to rank " + std::to_string(rank) + ", which is not the longest waiting");
        const auto it = std::find(waiting_.begin(), waiting_.end(), rank);
        if (it != waiting_.end()) waiting_.erase(it);
    }

    // Check every queued action against the oracle and route it.
    void drain_actions()
    {
        coord_action_t a;
        while (coord_.pop_action(&a)) {
            EXPECT(!r_.fail_seen && !r_.finish_seen, "an action after CA_FAIL or CA_FINISH");
            const std::string defaults = bad_defaults(a);
            EXPECT(defaults.empty(), defaults);
            if (for_a_rank(a.kind) && (a.rank < 0 || a.rank >= s_.n_ranks)) {
                EXPECT(false, "an action for rank " + std::to_string(a.rank) + ", which does not exist");
                continue;
            }
            switch (a.kind) {
            case CA_ASSIGN: {
                const int64_t k = a.index;
                EXPECT(k == a.d.index, "CA_ASSIGN index differs from its descriptor's");
                EXPECT(k == n_assigned_, "batch " + std::to_string(k) + " assigned out of order");
                EXPECT(k >= 0 && k < n_found_, "batch " + std::to_string(k) + " assigned before it was found");
                if (k < 0 || k >= (int64_t)s_.batches.size()) break;
                EXPECT(same_desc(a.d, s_.batches[(size_t)k]), "CA_ASSIGN descriptor differs");
                EXPECT(assigned_[(size_t)k] == 0, "batch " + std::to_string(k) + " assigned twice");
                ++assigned_[(size_t)k];
                ++n_assigned_;
                owner_[(size_t)k] = a.rank;
                answered(a.rank, "CA_ASSIGN");
                EXPECT(k - lowest_unwritten() < effective_window(), "the window was exceeded");
                ranks_[(size_t)a.rank].inbox.push_back(a);
                break;
            }
            case CA_NO_MORE:
                answered(a.rank, "CA_NO_MORE");
                EXPECT(scan_ended_, "CA_NO_MORE before the scan ended");
                EXPECT(n_assigned_ == (int64_t)s_.batches.size(), "CA_NO_MORE with batches unassigned");
                EXPECT(no_more_sent_[(size_t)a.rank] == 0, "CA_NO_MORE twice to one rank");
                ++no_more_sent_[(size_t)a.rank];
                ranks_[(size_t)a.rank].inbox.push_back(a);
                break;
            case CA_PLACE:
            case CA_SEND_TEXT: {
                const int64_t k = a.index;
                EXPECT((a.kind == CA_PLACE) == s_.file_mode, "CA_PLACE in stream mode or CA_SEND_TEXT in file mode");
                if (k < 0 || k >= (int64_t)s_.batches.size()) {
                    EXPECT(false, "placement of an unknown batch");
                    break;
                }
                for (int64_t j = 0; j <= k; ++j)
                    EXPECT(done_[(size_t)j], "batch " + std::to_string(k) + " placed before the length of batch " +
                                                 std::to_string(j) + " was known");
                EXPECT(a.offset == offsets_[(size_t)k], "batch " + std::to_string(k) + " placed at " +
                                                            std::to_string(a.offset) + ", not " +
                                                            std::to_string(offsets_[(size_t)k]));
                EXPECT(a.len == s_.lens[(size_t)k], "placement carries a wrong length");
                EXPECT(a.rank == owner_[(size_t)k], "placement sent to a rank that does not own the batch");
                EXPECT(issued_[(size_t)k] == 0, "batch placed twice");
                ++issued_[(size_t)k];
                if (a.len == 0) ++r_.n_zero_len;
                if (!s_.file_mode) {
                    EXPECT(!send_busy_, "two batches asked for at once in stream mode");
                    send_busy_ = true;
                }
                ranks_[(size_t)a.rank].inbox.push_back(a);
                break;
            }
            case CA_WARN:
                r_.warns.push_back(a.message);
                break;
            case CA_FAIL:
                r_.fail_seen = true;
                r_.fail_msg = a.message;
                aborted_ = true;   // the driver ends the run here
                break;
            case CA_FINISH: {
                EXPECT(!r_.finish_seen, "CA_FINISH twice");
                r_.finish_seen = true;
                EXPECT(lowest_unwritten() == (int64_t)s_.batches.size(), "CA_FINISH before every batch was written");
                for (int r = 0; r < s_.n_ranks; ++r)
                    EXPECT(no_more_sent_[(size_t)r] == 1,
                           "CA_FINISH before rank " + std::to_string(r) + " was told no more");
                break;
            }
            }
        }
    }

    // One event, chosen at random among those that can happen now. False when
    // none can.
    bool step()
    {
        struct ev_t { int kind; int rank; int weight; };
        std::vector<ev_t> ev;
        if (!scan_ended_) ev.push_back({0, -1, s_.scan_weight});
        for (int r = 0; r < s_.n_ranks; ++r) {
            const rank_sim_t &rk = ranks_[(size_t)r];
            if (!rk.requesting && !rk.no_more && (int)rk.inflight.size() < s_.rank_depth[r])
                ev.push_back({1, r, 4});
            if (!rk.inflight.empty()) ev.push_back({2, r, s_.rank_weight[r]});
            if (!rk.inbox.empty()) ev.push_back({3, r, 6});
            if (!to_root_[(size_t)r].empty()) ev.push_back({4, r, 6});
        }
        if (ev.empty()) return false;
        int total = 0;
        for (const ev_t &e : ev) total += e.weight;
        int pick = (int)(rng_() % (uint64_t)total);
        size_t i = 0;
        while (pick >= ev[i].weight) pick -= ev[i++].weight;
        const ev_t e = ev[i];
        switch (e.kind) {
        case 0: scan_step(); break;
        case 1:
            ranks_[(size_t)e.rank].requesting = true;
            waiting_.push_back(e.rank);
            call(coord_.on_request(e.rank), "on_request");
            if (is_waiting(e.rank) && n_found_ > n_assigned_) ++r_.n_window_waits;
            break;
        case 2: finish_batch(e.rank); break;
        case 3: rank_receive(e.rank); break;
        case 4: root_receive(e.rank); break;
        }
        return true;
    }

    void scan_step()
    {
        const size_t k = (size_t)n_found_;
        if (k < s_.batches.size()) {
            ++n_found_;
            const std::string &w = s_.batch_warn[k];
            call(coord_.on_batch_found(s_.batches[k], w.empty() ? NULL : w.c_str()), "on_batch_found");
            return;
        }
        scan_ended_ = true;
        const int rc = coord_.on_scan_end(s_.end_status, s_.end_msg.empty() ? NULL : s_.end_msg.c_str());
        call(rc, "on_scan_end");
    }

    void finish_batch(int r)
    {
        rank_sim_t &rk = ranks_[(size_t)r];
        const size_t i = s_.any_order ? (size_t)(rng_() % rk.inflight.size()) : 0;
        const int64_t k = rk.inflight[i];
        rk.inflight.erase(rk.inflight.begin() + (long)i);
        for (int64_t j = 0; j < k; ++j)
            if (!done_[(size_t)j]) {
                ++r_.n_out_of_order;
                break;
            }
        done_[(size_t)k] = true;
        call(coord_.on_done(r, k, s_.lens[(size_t)k]), "on_done");
    }

    // Rank r handles the next message from the root.
    void rank_receive(int r)
    {
        rank_sim_t &rk = ranks_[(size_t)r];
        const coord_action_t a = rk.inbox.front();
        rk.inbox.pop_front();
        switch (a.kind) {
        case CA_ASSIGN:
            EXPECT(rk.requesting, "a rank received a batch it did not ask for");
            EXPECT(!rk.no_more, "a batch received after CA_NO_MORE");
            // read_source's order: batch 0 (input_start) is a rank's first, and
            // a batch with `last` set (input_end) its last.
            if (a.index == 0) EXPECT(rk.got.empty(), "batch 0 is not its rank's first");
            if (!rk.got.empty()) {
                EXPECT(rk.got.back() < a.index, "a rank's batches out of order");
                EXPECT(!s_.batches[(size_t)rk.got.back()].last, "a batch after the last batch on its rank");
            }
            rk.got.push_back(a.index);
            if (s_.batches[(size_t)a.index].last) r_.last_rule = true;
            rk.requesting = false;
            rk.inflight.push_back(a.index);
            break;
        case CA_NO_MORE:
            EXPECT(rk.requesting, "CA_NO_MORE without a request");
            rk.requesting = false;
            rk.no_more = true;
            break;
        case CA_PLACE: {
            EXPECT(done_[(size_t)a.index], "a rank placed a batch it has not finished");
            const std::string text = make_text(a.index, a.len);
            const out_plan_t p = out_plan(a.offset, a.len, s_.block);
            // The owner writes the body; the head and the tail, each when it is
            // not empty, go to the root, followed by the WRITTEN report.
            for (uint64_t i = 0; i < p.body_len; ++i)
                put_byte(p.body_off + i, text[(size_t)(p.head_len + i)], r, true);
            if (p.head_len > 0) to_root_[(size_t)r].push_back(rank_msg(msg_t::M_FRAGMENT, r, a.index, a.offset, p.head_len));
            if (p.tail_len > 0)
                to_root_[(size_t)r].push_back(
                    rank_msg(msg_t::M_FRAGMENT, r, a.index, p.body_off + p.body_len, p.tail_len));
            to_root_[(size_t)r].push_back(rank_msg(msg_t::M_WRITTEN, r, a.index, 0, 0));
            break;
        }
        case CA_SEND_TEXT:
            EXPECT(done_[(size_t)a.index], "a rank sent the text of a batch it has not finished");
            to_root_[(size_t)r].push_back(rank_msg(msg_t::M_TEXT, r, a.index, a.offset, a.len));
            break;
        default:
            EXPECT(false, "a rank received an action meant for the root");
        }
    }

    // The root handles the next message from rank `from`.
    void root_receive(int from)
    {
        const msg_t m = to_root_[(size_t)from].front();
        to_root_[(size_t)from].pop_front();
        switch (m.kind) {
        case msg_t::M_FRAGMENT: {
            const std::string text = make_text(m.index, s_.lens[(size_t)m.index]);
            const uint64_t at = m.offset - offsets_[(size_t)m.index];
            for (uint64_t i = 0; i < m.len; ++i) put_byte(m.offset + i, text[(size_t)(at + i)], -1, false);
            break;
        }
        case msg_t::M_WRITTEN:
            written_[(size_t)m.index] = true;
            call(coord_.on_written(from, m.index), "on_written");
            break;
        case msg_t::M_TEXT:
            EXPECT(m.offset == stream_.size(), "stream text out of order");
            stream_ += make_text(m.index, m.len);
            written_[(size_t)m.index] = true;
            send_busy_ = false;
            call(coord_.on_written(from, m.index), "on_written");
            break;
        }
    }

    void finish_checks()
    {
        const size_t nb = s_.batches.size();
        if (s_.end_status == -2) {
            EXPECT(r_.fail_seen, "a scan error was not reported");
            EXPECT(r_.fail_msg == (s_.end_msg.empty() ? std::string("malformed record or read error in the input")
                                                      : s_.end_msg),
                   "the scan error's text changed: " + r_.fail_msg);
            EXPECT(!r_.finish_seen, "CA_FINISH after a scan error");
            EXPECT(coord_.failed(), "failed() is false after CA_FAIL");
            EXPECT(coord_.on_request(0) == -1, "an event after CA_FAIL was accepted");
            // Warnings found before the error were all forwarded, in order.
            std::vector<std::string> want;
            for (size_t k = 0; k < nb; ++k)
                if (!s_.batch_warn[k].empty()) want.push_back(s_.batch_warn[k]);
            EXPECT(r_.warns == want, "warnings before the scan error differ");
            return;
        }
        EXPECT(r_.finish_seen, "the run did not finish");
        EXPECT(coord_.finished() && !coord_.failed(), "finished() / failed() wrong at the end");
        EXPECT(r_.warns == expected_warns_, "the warnings forwarded differ from the scan's");
        for (size_t k = 0; k < nb; ++k) {
            EXPECT(assigned_[k] == 1, "batch " + std::to_string(k) + " assigned " + std::to_string(assigned_[k]) + " times");
            EXPECT(issued_[k] == 1, "batch " + std::to_string(k) + " placed " + std::to_string(issued_[k]) + " times");
        }
        for (int r = 0; r < s_.n_ranks; ++r) {
            const rank_sim_t &rk = ranks_[(size_t)r];
            EXPECT(rk.no_more && rk.inbox.empty() && to_root_[(size_t)r].empty() && rk.inflight.empty(),
                   "rank " + std::to_string(r) + " left with work or messages");
            if (rk.got.empty()) ++r_.n_idle_ranks;
        }
        EXPECT(coord_.total_len() == expected_.size(), "total_len() is not the output's length");
        coord_action_t a;
        EXPECT(!coord_.pop_action(&a), "an action left after CA_FINISH");
        if (s_.file_mode) {
            r_.output = file_;
            for (size_t i = 0; i < file_writer_.size(); ++i)
                if (file_writer_[i] == -2) {
                    EXPECT(false, "a hole in the output at " + std::to_string(i));
                    break;
                }
            // No block that holds body bytes is written by two processes.
            for (uint64_t b0 = 0; b0 < file_.size(); b0 += s_.block) {
                const uint64_t b1 = std::min<uint64_t>(b0 + s_.block, file_.size());
                bool body = false;
                int w = file_writer_[(size_t)b0];
                bool mixed = false;
                for (uint64_t i = b0; i < b1; ++i) {
                    body = body || file_body_[(size_t)i];
                    mixed = mixed || file_writer_[(size_t)i] != w;
                }
                EXPECT(!(body && mixed), "a block with body bytes written by two processes");
            }
        } else {
            r_.output = stream_;
        }
        EXPECT(r_.output == expected_, "the output is not the header and the batches in order");
    }

    const scenario_t &s_;
    std::mt19937_64 rng_;
    cohort_coord coord_;
    std::vector<rank_sim_t> ranks_;
    std::vector<std::deque<msg_t>> to_root_;
    std::deque<int> waiting_;          // ranks the coordinator owes an answer, in the order they asked
    std::vector<int> no_more_sent_;    // per rank: CA_NO_MORE received
    std::vector<int> assigned_, issued_;
    std::vector<int> owner_;
    std::vector<bool> done_, written_;
    std::vector<uint64_t> offsets_;
    std::string expected_, file_, stream_;
    std::vector<int> file_writer_;
    std::vector<bool> file_body_;
    std::vector<std::string> expected_warns_;
    int64_t n_found_ = 0, n_assigned_ = 0;
    bool scan_ended_ = false, send_busy_ = false, aborted_ = false;
    sim_result_t r_;
};

// A random scenario for `n_ranks` ranks in the given output mode.
scenario_t random_scenario(std::mt19937_64 &rng, bool file_mode, int n_ranks)
{
    scenario_t s;
    s.n_ranks = n_ranks;
    s.file_mode = file_mode;
    s.window = rng() % 4 == 0 ? (int)(1 + rng() % 3) : 0;
    s.header_len = rng() % 5 == 0 ? 0 : rng() % 300;
    static const uint64_t blocks[] = {1, 16, 64, 512};
    s.block = blocks[rng() % 4];
    const size_t nb = rng() % 8 == 0 ? 0 : 1 + rng() % 30;
    std::vector<int32_t> n_reads;
    for (size_t k = 0; k < nb; ++k) n_reads.push_back((int32_t)(1 + rng() % 40));
    const bool last_flag = rng() % 2 == 0;
    s.batches = make_batches(n_reads, rng() % 2 == 0, last_flag, rng);
    s.batch_warn.assign(nb, std::string());
    if (nb > 0 && last_flag && rng() % 2 == 0) s.batch_warn[nb - 1] = WARN_R2_SHORT;
    const int end = (int)(rng() % 10);
    if (end == 0) {
        s.end_status = -2;
        s.end_msg = rng() % 2 == 0 ? SCAN_ERROR : "";
    } else if (end <= 3) {
        s.end_msg = WARN_R1_SHORT;
    }
    for (size_t k = 0; k < nb; ++k) {
        const int shape = (int)(rng() % 10);
        uint64_t len;
        if (shape == 0) len = 0;
        else if (shape == 1) len = s.block * (1 + rng() % 4);
        else if (shape == 2) len = 1 + rng() % 8;
        else len = rng() % 1500;
        s.lens.push_back(len);
    }
    s.scan_weight = (int)(1 + rng() % 30);
    for (int r = 0; r < n_ranks; ++r) {
        // Some ranks are much slower than others, so fast ones finish early.
        s.rank_weight.push_back(rng() % 4 == 0 ? 1 : (int)(2 + rng() % 12));
        s.rank_depth.push_back((int)(1 + rng() % 3));
    }
    s.any_order = rng() % 2 == 0;
    return s;
}

// Run `n_seeds` random scenarios; stop at the first that breaks an invariant.
// Then check that the scenarios reached every case the simulator is for.
void run_random(bool file_mode, uint64_t seed0, int n_seeds)
{
    int out_of_order = 0, window_waits = 0, zero_len = 0, idle_ranks = 0, last_rule = 0;
    int failed = 0, finished = 0, empty_runs = 0, warned = 0, multi_rank = 0;
    for (int i = 0; i < n_seeds; ++i) {
        const uint64_t seed = seed0 + (uint64_t)i;
        std::mt19937_64 rng(seed);
        const int n_ranks = 1 + (int)(rng() % 8);
        const scenario_t s = random_scenario(rng, file_mode, n_ranks);
        INFO("seed=" << seed << " ranks=" << s.n_ranks << " batches=" << s.batches.size()
                     << " window=" << s.window << " block=" << s.block << " end=" << s.end_status);
        simulator sim(s, seed * 7919 + 1);
        const sim_result_t r = sim.run();
        if (r.n_violations > 0) return;
        out_of_order += r.n_out_of_order;
        window_waits += r.n_window_waits;
        zero_len += r.n_zero_len;
        idle_ranks += r.n_idle_ranks;
        last_rule += r.last_rule;
        failed += r.fail_seen;
        finished += r.finish_seen;
        empty_runs += s.batches.empty();
        warned += !r.warns.empty();
        multi_rank += s.n_ranks > 1;
    }
    CHECK(out_of_order > 0);
    CHECK(window_waits > 0);
    CHECK(zero_len > 0);
    CHECK(idle_ranks > 0);
    CHECK(last_rule > 0);
    CHECK(failed > 0);
    CHECK(finished > 0);
    CHECK(empty_runs > 0);
    CHECK(warned > 0);
    CHECK(multi_rank > 0);
}

// Run `n` one-rank scenarios from `seed0`, with the scan much slower or much
// faster than the rank.
void run_one_rank(uint64_t seed0, int n)
{
    for (uint64_t seed = seed0; seed < seed0 + (uint64_t)n; ++seed) {
        std::mt19937_64 rng(seed);
        scenario_t s = random_scenario(rng, seed % 2 == 0, 1);
        s.scan_weight = seed % 3 == 0 ? 1 : 60;
        INFO("seed=" << seed);
        simulator sim(s, seed);
        if (sim.run().n_violations > 0) break;
    }
}

// Pop every queued action.
std::vector<coord_action_t> pop_all(cohort_coord &c)
{
    std::vector<coord_action_t> v;
    coord_action_t a;
    while (c.pop_action(&a)) v.push_back(a);
    return v;
}

std::vector<cohort_desc_t> simple_batches(size_t n, bool last_flag = false)
{
    std::mt19937_64 rng(n);
    return make_batches(std::vector<int32_t>(n, 4), true, last_flag, rng);
}

// A differential check of the event rules. Random events, most legal and some
// not, are fed to the coordinator, and an independent model of the rules
// decides whether each must be accepted and what it must queue. The simulator
// above makes legal events only; this reaches every rejection, in every batch
// state and in both modes, and checks that after one nothing is accepted.
struct model_result_t {
    std::string mismatch;   // the first disagreement with the model, or empty
    int n_rejected = 0;     // runs that ended with a rejected event
    int n_failed = 0;       // runs that ended with a scan error
    int n_finished = 0;     // runs that ended with CA_FINISH
};

enum model_state { MS_FOUND, MS_ASSIGNED, MS_DONE, MS_ISSUED, MS_WRITTEN };

model_result_t model_run(uint64_t seed)
{
    std::mt19937_64 rng(seed);
    model_result_t res;
    const int n_ranks = 1 + (int)(rng() % 4);
    const bool file_mode = rng() % 2 == 0;
    const int window_arg = rng() % 3 == 0 ? (int)(1 + rng() % 3) : 0;
    const int64_t window = window_arg != 0 ? window_arg : 2 * (int64_t)n_ranks + 2;
    const uint64_t header_len = rng() % 50;
    cohort_coord c(n_ranks, header_len, file_mode, window_arg);

    // The model: per batch found, its state, owner and length; the ranks
    // waiting, in the order they asked; the ranks told there are no more.
    std::vector<int> state, owner;
    std::vector<uint64_t> len;
    std::vector<cohort_desc_t> descs;
    std::deque<int> waiting;
    std::vector<char> no_more((size_t)n_ranks, 0);
    bool scan_ended = false, last_found = false, finished = false;
    int64_t reads = 0;
    uint64_t at = 0;
    // The lowest batch whose state is below `s` (the number of batches found if none).
    const auto lowest_below = [&](int s) {
        int64_t k = 0;
        while (k < (int64_t)state.size() && state[(size_t)k] >= s) ++k;
        return k;
    };
    const auto next_desc = [&] {
        cohort_desc_t d = zero_desc();
        d.index = (int64_t)state.size();
        d.first_read = reads;
        d.n_reads = 2;
        d.ubeg[0] = at;
        d.uend[0] = at + 10;
        d.last = rng() % 6 == 0;
        return d;
    };
    const auto pick = [&](int s) {   // a random batch in state s, or -1
        std::vector<int64_t> v;
        for (size_t k = 0; k < state.size(); ++k)
            if (state[k] == s) v.push_back((int64_t)k);
        return v.empty() ? (int64_t)-1 : v[(size_t)(rng() % v.size())];
    };
    const auto free_rank = [&] {     // a rank that may ask, or -1
        std::vector<int> v;
        for (int r = 0; r < n_ranks; ++r)
            if (!no_more[(size_t)r] && std::find(waiting.begin(), waiting.end(), r) == waiting.end())
                v.push_back(r);
        return v.empty() ? -1 : v[(size_t)(rng() % v.size())];
    };
    // Once stopped, every event the model would accept now is rejected and
    // queues nothing.
    const auto check_stopped = [&](const char *after) {
        std::vector<std::pair<const char *, int>> tried;
        const int r = free_rank();
        if (r >= 0) tried.push_back({"a request", c.on_request(r)});
        const int64_t k_done = pick(MS_ASSIGNED);
        if (k_done >= 0) tried.push_back({"a batch done", c.on_done(owner[(size_t)k_done], k_done, 1)});
        const int64_t k_written = pick(MS_ISSUED);
        if (k_written >= 0) tried.push_back({"a batch written", c.on_written(owner[(size_t)k_written], k_written)});
        if (!scan_ended && !last_found) tried.push_back({"a batch found", c.on_batch_found(next_desc(), NULL)});
        if (!scan_ended) tried.push_back({"the scan's end", c.on_scan_end(0, NULL)});
        for (const auto &t : tried)
            if (t.second != -1) res.mismatch = std::string(t.first) + " accepted after " + after;
        coord_action_t a;
        if (c.pop_action(&a)) res.mismatch = std::string("an action queued after ") + after;
        if (!c.failed()) res.mismatch = std::string("failed() is false after ") + after;
    };

    for (int step = 0; step < 300 && !finished && res.mismatch.empty(); ++step) {
        const int64_t n = (int64_t)state.size();
        const bool want_legal = rng() % 24 != 0;
        const int ev = (int)(rng() % 5);
        const auto any_rank = [&] { return (int)(rng() % (uint64_t)(n_ranks + 2)) - 1; };   // -1 .. n_ranks
        int rc = 0, status = 0;
        bool legal = false;
        if (ev == 0) {   // a batch found
            if (want_legal && (scan_ended || last_found)) continue;
            cohort_desc_t d = next_desc();
            if (!want_legal) {
                if (rng() % 2 == 0) d.index += 1;
                else d.first_read += 1;
            }
            legal = !scan_ended && !last_found && d.index == n && d.first_read == reads;
            rc = c.on_batch_found(d, NULL);
            if (rc == 0 && legal) {
                state.push_back(MS_FOUND);
                descs.push_back(d);
                owner.push_back(-1);
                len.push_back(0);
                reads += d.n_reads;
                at = d.uend[0];
                last_found = d.last != 0;
            }
        } else if (ev == 1) {   // the scan's end
            if (want_legal && (scan_ended || rng() % 4 != 0)) continue;
            status = want_legal ? (rng() % 6 == 0 ? -2 : 0) : (rng() % 2 == 0 ? 0 : 1);
            legal = !scan_ended && status != 1;
            rc = c.on_scan_end(status, status == -2 ? SCAN_ERROR : NULL);
            if (rc == 0 && legal) scan_ended = true;
        } else if (ev == 2) {   // a request
            const int rank = want_legal ? free_rank() : any_rank();
            if (want_legal && rank < 0) continue;
            legal = rank >= 0 && rank < n_ranks && !no_more[(size_t)rank] &&
                    std::find(waiting.begin(), waiting.end(), rank) == waiting.end();
            rc = c.on_request(rank);
            if (rc == 0 && legal) waiting.push_back(rank);
        } else {   // a batch done (3) or written (4)
            const int need = ev == 3 ? MS_ASSIGNED : MS_ISSUED;
            int64_t k;
            int rank;
            if (want_legal) {
                k = pick(need);
                if (k < 0) continue;
                rank = owner[(size_t)k];
            } else {
                // Mostly the owner, so the event is wrong only in the batch's state.
                k = (int64_t)(rng() % (uint64_t)(n + 2)) - 1;
                rank = k >= 0 && k < n && owner[(size_t)k] >= 0 && rng() % 4 != 0 ? owner[(size_t)k] : any_rank();
            }
            legal = rank >= 0 && rank < n_ranks && k >= 0 && k < n && state[(size_t)k] == need &&
                    owner[(size_t)k] == rank;
            const uint64_t l = rng() % 20;
            rc = ev == 3 ? c.on_done(rank, k, l) : c.on_written(rank, k);
            if (rc == 0 && legal) {
                state[(size_t)k] = ev == 3 ? MS_DONE : MS_WRITTEN;
                if (ev == 3) len[(size_t)k] = l;
            }
        }
        const std::string at_step = "step " + std::to_string(step) + ", event " + std::to_string(ev) + ": ";
        const int64_t nb = (int64_t)state.size();   // with a batch this event found
        if ((rc == 0) != legal) {
            res.mismatch = at_step + (legal ? "a legal event rejected: " + c.error() : "an impossible event accepted");
            break;
        }
        if (rc != 0) {
            ++res.n_rejected;
            check_stopped("-1");
            break;
        }
        if (status == -2) {
            coord_action_t a;
            if (!c.pop_action(&a) || a.kind != CA_FAIL || a.message != SCAN_ERROR || !bad_defaults(a).empty())
                res.mismatch = at_step + "the scan error did not queue CA_FAIL first";
            ++res.n_failed;
            check_stopped("CA_FAIL");
            break;
        }
        coord_action_t a;
        while (res.mismatch.empty() && c.pop_action(&a)) {
            const std::string bad = bad_defaults(a);
            if (!bad.empty()) {
                res.mismatch = at_step + bad;
                break;
            }
            if (finished) res.mismatch = at_step + "an action after CA_FINISH";
            if (for_a_rank(a.kind) && (a.rank < 0 || a.rank >= n_ranks)) {
                res.mismatch = at_step + "an action for a rank that does not exist";
                break;
            }
            const int64_t k = a.index;
            switch (a.kind) {
            case CA_ASSIGN:
                if (waiting.empty() || waiting.front() != a.rank) res.mismatch = at_step + "CA_ASSIGN not to the longest waiting";
                else if (k != lowest_below(MS_ASSIGNED) || k >= nb || !same_desc(a.d, descs[(size_t)k]))
                    res.mismatch = at_step + "CA_ASSIGN out of order";
                else if (k - lowest_below(MS_WRITTEN) >= window) res.mismatch = at_step + "the window was exceeded";
                else {
                    state[(size_t)k] = MS_ASSIGNED;
                    owner[(size_t)k] = a.rank;
                    waiting.pop_front();
                }
                break;
            case CA_NO_MORE:
                if (waiting.empty() || waiting.front() != a.rank || !scan_ended || lowest_below(MS_ASSIGNED) != nb)
                    res.mismatch = at_step + "CA_NO_MORE not due";
                no_more[(size_t)a.rank] = 1;
                if (!waiting.empty()) waiting.pop_front();
                break;
            case CA_PLACE:
            case CA_SEND_TEXT: {
                uint64_t off = header_len;
                for (int64_t j = 0; j < k && j < nb; ++j) off += len[(size_t)j];
                const bool due = k >= 0 && k < nb && state[(size_t)k] == MS_DONE && k == lowest_below(MS_ISSUED) &&
                                 (file_mode || lowest_below(MS_WRITTEN) == k);
                if ((a.kind == CA_PLACE) != file_mode || !due || a.rank != owner[(size_t)k] ||
                    a.len != len[(size_t)k] || a.offset != off)
                    res.mismatch = at_step + "a wrong CA_PLACE or CA_SEND_TEXT";
                else state[(size_t)k] = MS_ISSUED;
                break;
            }
            case CA_FINISH:
                if (!scan_ended || lowest_below(MS_WRITTEN) != nb ||
                    std::count(no_more.begin(), no_more.end(), 1) != n_ranks)
                    res.mismatch = at_step + "CA_FINISH not due";
                finished = true;
                ++res.n_finished;
                break;
            default:
                res.mismatch = at_step + "an unexpected action";
            }
        }
        if (!res.mismatch.empty()) break;
        // Nothing due is held back: an answer, a placement, CA_FINISH.
        const int64_t na = lowest_below(MS_ASSIGNED), ni = lowest_below(MS_ISSUED), nw = lowest_below(MS_WRITTEN);
        if (!waiting.empty() && ((na < nb && na - nw < window) || (na == nb && scan_ended)))
            res.mismatch = at_step + "a request left unanswered";
        else if (ni < nb && state[(size_t)ni] == MS_DONE && (file_mode || nw == ni))
            res.mismatch = at_step + "a batch left unplaced";
        else if (!finished && scan_ended && nw == nb && std::count(no_more.begin(), no_more.end(), 1) == n_ranks)
            res.mismatch = at_step + "CA_FINISH held back";
    }
    return res;
}

// Run `n_seeds` model runs; stop at the first disagreement, then check the
// runs reached a rejection, a scan error and a finish.
void run_model(uint64_t seed0, int n_seeds)
{
    model_result_t all;
    for (int i = 0; i < n_seeds; ++i) {
        const model_result_t r = model_run(seed0 + (uint64_t)i);
        if (!r.mismatch.empty()) {
            FAIL_CHECK("seed " << seed0 + (uint64_t)i << ": " << r.mismatch);
            return;
        }
        all.n_rejected += r.n_rejected;
        all.n_failed += r.n_failed;
        all.n_finished += r.n_finished;
    }
    CHECK(all.n_rejected > 0);
    CHECK(all.n_failed > 0);
    CHECK(all.n_finished > 0);
}

#undef EXPECT

} // namespace

TEST_SUITE("unit/cohort_coord")
{

// Each random case runs few enough seeds to stay within the unit-test time
// budget in the slower builds (-O0, sanitizers) too.
TEST_CASE("random runs in file mode write the header and every batch in order, each once (1)")
{
    run_random(true, 1000, 63);
}

TEST_CASE("random runs in file mode write the header and every batch in order, each once (2)")
{
    run_random(true, 1063, 62);
}

TEST_CASE("random runs in file mode write the header and every batch in order, each once (3)")
{
    run_random(true, 2000, 63);
}

TEST_CASE("random runs in file mode write the header and every batch in order, each once (4)")
{
    run_random(true, 2063, 62);
}

TEST_CASE("random runs in stream mode write the header and every batch in order, one at a time (1)")
{
    run_random(false, 5000, 63);
}

TEST_CASE("random runs in stream mode write the header and every batch in order, one at a time (2)")
{
    run_random(false, 5063, 62);
}

TEST_CASE("random runs in stream mode write the header and every batch in order, one at a time (3)")
{
    run_random(false, 6000, 63);
}

TEST_CASE("random runs in stream mode write the header and every batch in order, one at a time (4)")
{
    run_random(false, 6063, 62);
}

TEST_CASE("random runs on one rank, with the scan slower and faster than the rank (1)")
{
    run_one_rank(9000, 60);
}

TEST_CASE("random runs on one rank, with the scan slower and faster than the rank (2)")
{
    run_one_rank(9060, 60);
}

TEST_CASE("a batch is placed only once its length and every earlier one are known")
{
    cohort_coord c(2, 100, true);
    const std::vector<cohort_desc_t> b = simple_batches(3, true);
    for (const cohort_desc_t &d : b) REQUIRE(c.on_batch_found(d, NULL) == 0);
    REQUIRE(c.on_scan_end(0, NULL) == 0);
    REQUIRE(c.on_request(0) == 0);
    REQUIRE(c.on_request(1) == 0);
    std::vector<coord_action_t> a = pop_all(c);
    REQUIRE(a.size() == 2);
    CHECK((a[0].kind == CA_ASSIGN && a[0].rank == 0 && a[0].index == 0));
    CHECK((a[1].kind == CA_ASSIGN && a[1].rank == 1 && a[1].index == 1));
    REQUIRE(c.on_request(1) == 0);   // rank 1 reads ahead
    a = pop_all(c);
    REQUIRE(a.size() == 1);
    CHECK((a[0].kind == CA_ASSIGN && a[0].rank == 1 && a[0].index == 2 && a[0].d.last == 1));

    // Batch 1 finishes first: nothing can be placed until batch 0's length is known.
    REQUIRE(c.on_done(1, 1, 40) == 0);
    CHECK(pop_all(c).empty());
    // The length counts every batch reported done, placed or not.
    CHECK(c.total_len() == 140);
    REQUIRE(c.on_done(0, 0, 25) == 0);
    a = pop_all(c);
    REQUIRE(a.size() == 2);
    CHECK((a[0].kind == CA_PLACE && a[0].rank == 0 && a[0].index == 0 && a[0].offset == 100 && a[0].len == 25));
    CHECK((a[1].kind == CA_PLACE && a[1].rank == 1 && a[1].index == 1 && a[1].offset == 125 && a[1].len == 40));
    REQUIRE(c.on_done(1, 2, 0) == 0);   // a batch with no text is placed too
    a = pop_all(c);
    REQUIRE(a.size() == 1);
    CHECK((a[0].kind == CA_PLACE && a[0].index == 2 && a[0].offset == 165 && a[0].len == 0));
    CHECK(c.total_len() == 165);

    // The ranks ask again: there is nothing left.
    REQUIRE(c.on_request(0) == 0);
    REQUIRE(c.on_request(1) == 0);
    a = pop_all(c);
    REQUIRE(a.size() == 2);
    CHECK((a[0].kind == CA_NO_MORE && a[0].rank == 0));
    CHECK((a[1].kind == CA_NO_MORE && a[1].rank == 1));
    // Not finished until every batch is written.
    REQUIRE(c.on_written(1, 1) == 0);
    REQUIRE(c.on_written(1, 2) == 0);
    CHECK(pop_all(c).empty());
    CHECK_FALSE(c.finished());
    REQUIRE(c.on_written(0, 0) == 0);
    a = pop_all(c);
    REQUIRE(a.size() == 1);
    CHECK(a[0].kind == CA_FINISH);
    CHECK(c.finished());
    CHECK_FALSE(c.failed());
}

TEST_CASE("random legal and illegal events agree with an independent model of the rules (1)")
{
    run_model(1, 2000);
}

TEST_CASE("random legal and illegal events agree with an independent model of the rules (2)")
{
    run_model(2001, 2000);
}

TEST_CASE("random legal and illegal events agree with an independent model of the rules (3)")
{
    run_model(100001, 2000);
}

TEST_CASE("random legal and illegal events agree with an independent model of the rules (4)")
{
    run_model(102001, 2000);
}

TEST_CASE("stream mode asks for one batch's text at a time, in order")
{
    cohort_coord c(2, 10, false);
    const std::vector<cohort_desc_t> b = simple_batches(2);
    for (const cohort_desc_t &d : b) REQUIRE(c.on_batch_found(d, NULL) == 0);
    REQUIRE(c.on_request(0) == 0);
    REQUIRE(c.on_request(1) == 0);
    std::vector<coord_action_t> a = pop_all(c);
    REQUIRE(a.size() == 2);
    CHECK((a[0].kind == CA_ASSIGN && a[0].rank == 0 && a[0].index == 0));
    CHECK((a[1].kind == CA_ASSIGN && a[1].rank == 1 && a[1].index == 1));
    REQUIRE(c.on_done(1, 1, 7) == 0);
    REQUIRE(c.on_done(0, 0, 3) == 0);
    a = pop_all(c);
    REQUIRE(a.size() == 1);
    CHECK((a[0].kind == CA_SEND_TEXT && a[0].rank == 0 && a[0].index == 0 && a[0].offset == 10 && a[0].len == 3));
    REQUIRE(c.on_written(0, 0) == 0);
    a = pop_all(c);
    REQUIRE(a.size() == 1);
    CHECK((a[0].kind == CA_SEND_TEXT && a[0].rank == 1 && a[0].index == 1 && a[0].offset == 13 && a[0].len == 7));
}

TEST_CASE("no batch is assigned past the window")
{
    cohort_coord c(1, 0, true, 2);
    CHECK(c.window() == 2);
    const std::vector<cohort_desc_t> b = simple_batches(4);
    for (const cohort_desc_t &d : b) REQUIRE(c.on_batch_found(d, NULL) == 0);
    REQUIRE(c.on_request(0) == 0);
    std::vector<coord_action_t> a = pop_all(c);
    REQUIRE(a.size() == 1);
    CHECK((a[0].kind == CA_ASSIGN && a[0].index == 0));
    REQUIRE(c.on_request(0) == 0);
    a = pop_all(c);
    REQUIRE(a.size() == 1);
    CHECK((a[0].kind == CA_ASSIGN && a[0].index == 1));
    REQUIRE(c.on_request(0) == 0);   // batches 0 and 1 are out: the window is full
    CHECK(pop_all(c).empty());
    REQUIRE(c.on_done(0, 0, 5) == 0);
    a = pop_all(c);                  // placed, but not yet written
    REQUIRE(a.size() == 1);
    CHECK((a[0].kind == CA_PLACE && a[0].index == 0));
    REQUIRE(c.on_written(0, 0) == 0);
    a = pop_all(c);
    REQUIRE(a.size() == 1);
    CHECK((a[0].kind == CA_ASSIGN && a[0].index == 2));
}

TEST_CASE("the default window is 2 * ranks + 2")
{
    CHECK(cohort_coord::default_window(1) == 4);
    CHECK(cohort_coord::default_window(2) == 6);
    CHECK(cohort_coord::default_window(8) == 18);
    CHECK(cohort_coord::default_window(INT_MAX) == INT_MAX);
    CHECK(cohort_coord(3, 0, true).window() == 8);
}

TEST_CASE("a run with no batches tells every rank there are none and finishes")
{
    for (int order = 0; order < 2; ++order) {
        cohort_coord c(3, 50, order == 0);
        if (order == 0) REQUIRE(c.on_scan_end(0, NULL) == 0);
        for (int r = 0; r < 3; ++r) REQUIRE(c.on_request(r) == 0);
        if (order == 1) {
            CHECK_FALSE(c.finished());
            CHECK(pop_all(c).empty());   // requests wait for the scan
            REQUIRE(c.on_scan_end(0, NULL) == 0);
        }
        const std::vector<coord_action_t> a = pop_all(c);
        REQUIRE(a.size() == 4);
        for (int r = 0; r < 3; ++r) CHECK((a[(size_t)r].kind == CA_NO_MORE && a[(size_t)r].rank == r));
        CHECK(a[3].kind == CA_FINISH);
        CHECK(c.total_len() == 50);
    }
}

TEST_CASE("requests are answered in the order they came, not by rank")
{
    const std::vector<cohort_desc_t> b = simple_batches(3);
    cohort_coord c(3, 0, true);
    for (const int r : {2, 0, 1}) REQUIRE(c.on_request(r) == 0);
    CHECK(pop_all(c).empty());
    for (int k = 0; k < 3; ++k) {
        REQUIRE(c.on_batch_found(b[(size_t)k], NULL) == 0);
        const std::vector<coord_action_t> a = pop_all(c);
        REQUIRE(a.size() == 1);
        CHECK((a[0].kind == CA_ASSIGN && a[0].index == k && a[0].rank == (k == 0 ? 2 : k == 1 ? 0 : 1)));
    }

    cohort_coord e(3, 0, false);
    for (const int r : {1, 2, 0}) REQUIRE(e.on_request(r) == 0);
    REQUIRE(e.on_scan_end(0, NULL) == 0);
    const std::vector<coord_action_t> a = pop_all(e);
    REQUIRE(a.size() == 4);
    CHECK((a[0].kind == CA_NO_MORE && a[0].rank == 1));
    CHECK((a[1].kind == CA_NO_MORE && a[1].rank == 2));
    CHECK((a[2].kind == CA_NO_MORE && a[2].rank == 0));
    CHECK(a[3].kind == CA_FINISH);
}

TEST_CASE("the first batch may start anywhere; the others where the previous ended")
{
    std::vector<cohort_desc_t> b = simple_batches(2);
    // The scan can start past the start of each input (cohort_border.h).
    const uint64_t shift[2] = {7, 9};
    for (cohort_desc_t &d : b)
        for (int i = 0; i < 2; ++i) {
            d.ubeg[i] += shift[i];
            d.uend[i] += shift[i];
        }
    cohort_coord c(1, 0, true);
    CHECK(c.on_batch_found(b[0], NULL) == 0);
    CHECK(c.on_batch_found(b[1], NULL) == 0);
    CHECK_FALSE(c.failed());
}

TEST_CASE("a length that just fits the output is accepted")
{
    const std::vector<cohort_desc_t> b = simple_batches(2);
    cohort_coord c(2, 100, true);
    for (const cohort_desc_t &d : b) REQUIRE(c.on_batch_found(d, NULL) == 0);
    REQUIRE(c.on_request(0) == 0);
    REQUIRE(c.on_request(1) == 0);
    REQUIRE(c.on_done(0, 0, UINT64_MAX - 200) == 0);
    CHECK(c.on_done(1, 1, 100) == 0);   // the header is 100 bytes
    CHECK(c.total_len() == UINT64_MAX);
    CHECK_FALSE(c.failed());
}

TEST_CASE("the scan's warnings are queued when they come, and its error ends the run")
{
    // A batch's warning comes before the assignment of that batch, and the
    // end's warning before the answers the end allows: a single process
    // prints each as it reads.
    cohort_coord c(1, 0, true);
    const std::vector<cohort_desc_t> b = simple_batches(2, true);
    REQUIRE(c.on_batch_found(b[0], NULL) == 0);
    REQUIRE(c.on_request(0) == 0);
    std::vector<coord_action_t> a = pop_all(c);
    REQUIRE(a.size() == 1);
    CHECK((a[0].kind == CA_ASSIGN && a[0].index == 0));
    REQUIRE(c.on_request(0) == 0);   // waits for batch 1
    REQUIRE(c.on_batch_found(b[1], WARN_R2_SHORT) == 0);
    a = pop_all(c);
    REQUIRE(a.size() == 2);
    CHECK((a[0].kind == CA_WARN && a[0].rank == -1 && a[0].message == WARN_R2_SHORT));
    CHECK((a[1].kind == CA_ASSIGN && a[1].index == 1));
    REQUIRE(c.on_request(0) == 0);   // waits for the scan's end
    REQUIRE(c.on_scan_end(0, WARN_R1_SHORT) == 0);
    a = pop_all(c);
    REQUIRE(a.size() == 2);
    CHECK((a[0].kind == CA_WARN && a[0].rank == -1 && a[0].message == WARN_R1_SHORT));
    CHECK((a[1].kind == CA_NO_MORE && a[1].rank == 0));

    // The error queues CA_FAIL and nothing else: rank 1's request stays unanswered.
    cohort_coord e(2, 0, true);
    REQUIRE(e.on_batch_found(b[0], NULL) == 0);
    REQUIRE(e.on_request(0) == 0);
    REQUIRE(e.on_request(1) == 0);
    REQUIRE(e.on_scan_end(-2, SCAN_ERROR) == 0);
    a = pop_all(e);
    REQUIRE(a.size() == 2);
    CHECK((a[0].kind == CA_ASSIGN && a[0].rank == 0 && a[0].index == 0));
    CHECK((a[1].kind == CA_FAIL && a[1].rank == -1 && a[1].message == SCAN_ERROR));
    CHECK(e.failed());
    CHECK_FALSE(e.finished());
    CHECK(e.error().empty());   // no event was wrong

    cohort_coord g(1, 0, false);
    REQUIRE(g.on_scan_end(-2, NULL) == 0);
    a = pop_all(g);
    REQUIRE(a.size() == 1);
    CHECK((a[0].kind == CA_FAIL && !a[0].message.empty()));
}

TEST_CASE("after -1 or CA_FAIL, every event is rejected and queues nothing")
{
    const std::vector<cohort_desc_t> b = simple_batches(3);
    // Each event is legal in the state `prepared` leaves: batch 0 placed or
    // sent for, batch 1 assigned, batch 2 not yet found, the scan not ended.
    struct event_t {
        const char *name;   // as check_live names it
        int (*call)(cohort_coord &, const std::vector<cohort_desc_t> &);
    };
    const event_t events[] = {
        {"a batch found", [](cohort_coord &c, const std::vector<cohort_desc_t> &v) { return c.on_batch_found(v[2], NULL); }},
        {"the scan's end", [](cohort_coord &c, const std::vector<cohort_desc_t> &) { return c.on_scan_end(0, NULL); }},
        {"a request", [](cohort_coord &c, const std::vector<cohort_desc_t> &) { return c.on_request(0); }},
        {"a batch done", [](cohort_coord &c, const std::vector<cohort_desc_t> &) { return c.on_done(1, 1, 5); }},
        {"a batch written", [](cohort_coord &c, const std::vector<cohort_desc_t> &) { return c.on_written(0, 0); }},
    };
    for (int mode = 0; mode < 2; ++mode) {
        const auto prepared = [&b, mode](cohort_coord &c) {
            REQUIRE(c.on_batch_found(b[0], NULL) == 0);
            REQUIRE(c.on_batch_found(b[1], NULL) == 0);
            REQUIRE(c.on_request(0) == 0);
            REQUIRE(c.on_request(1) == 0);
            REQUIRE(c.on_done(0, 0, 5) == 0);
            const std::vector<coord_action_t> a = pop_all(c);
            REQUIRE(a.size() == 3);
            CHECK(a[2].kind == (mode == 0 ? CA_PLACE : CA_SEND_TEXT));
        };
        for (const event_t &ev : events) {
            INFO((mode == 0 ? "file mode: " : "stream mode: ") << ev.name);
            // Without the stop, the event is accepted.
            {
                cohort_coord c(2, 100, mode == 0);
                prepared(c);
                CHECK(ev.call(c, b) == 0);
            }
            // After a rejected event: -1, nothing queued, the first error kept.
            {
                cohort_coord c(2, 100, mode == 0);
                prepared(c);
                REQUIRE(c.on_request(7) == -1);
                const std::string first = c.error();
                CHECK(ev.call(c, b) == -1);
                CHECK(pop_all(c).empty());
                CHECK(c.error() == first);
            }
            // After the scan's error: -1, nothing queued, and error() says why.
            {
                cohort_coord c(2, 100, mode == 0);
                prepared(c);
                REQUIRE(c.on_scan_end(-2, SCAN_ERROR) == 0);
                REQUIRE(pop_all(c).size() == 1);
                CHECK(ev.call(c, b) == -1);
                CHECK(pop_all(c).empty());
                CHECK(c.error() == std::string(ev.name) + " after the scan failed");
            }
        }
    }
}

TEST_CASE("impossible events are rejected and stop the coordinator")
{
    const std::vector<cohort_desc_t> b = simple_batches(3, true);
    typedef const std::vector<cohort_desc_t> &batches_t;
    enum { FILE_MODE = 1, STREAM_MODE = 2, BOTH = 3 };
    struct case_t {
        const char *name;
        int modes;   // the output modes the case runs in
        // Legal events that set the case up: each must be accepted.
        std::vector<int> (*setup)(cohort_coord &, batches_t);
        // The impossible event.
        int (*bad)(cohort_coord &, batches_t);
        // Text error() must contain: the case was rejected for its own reason.
        const char *why;
        const char *why_stream;   // in stream mode, if it differs
    };
    // The batch after b[2] (whose `last` is set), for the case that finds one.
    static auto after_last = [](batches_t v) {
        cohort_desc_t d = v[2];
        d.index = 3;
        d.first_read += d.n_reads;
        d.ubeg[0] = d.uend[0];
        d.ubeg[1] = d.uend[1];
        d.last = 0;
        return d;
    };
    // Batch 2, with one field wrong.
    static auto altered = [](batches_t v, int what) {
        cohort_desc_t d = v[2];
        switch (what) {
        case 0: d.first_read += 1; break;
        case 1: d.ubeg[0] += 1; break;
        case 2: d.ubeg[1] += 1; break;
        case 3: d.n_reads = 0; break;
        case 4: d.uend[0] = d.ubeg[0] - 1; break;
        default: d.uend[1] = d.ubeg[1] - 1; break;   // ubeg[1] > 0: batch 2 is not the first
        }
        return d;
    };
    typedef std::vector<int> none_t;
    // Each starts from: batches 0 and 1 found, rank 0 holding batch 0, rank 1 batch 1.
    const case_t cases[] = {
        {"a batch done twice", BOTH, [](cohort_coord &c, batches_t) { return none_t{c.on_done(0, 0, 5)}; },
         [](cohort_coord &c, batches_t) { return c.on_done(0, 0, 5); }, "a second time", NULL},
        {"a batch done twice while an earlier length is unknown", BOTH,
         [](cohort_coord &c, batches_t) { return none_t{c.on_done(1, 1, 5)}; },
         [](cohort_coord &c, batches_t) { return c.on_done(1, 1, 7); }, "a second time", NULL},
        {"a batch done after it was written", BOTH,
         [](cohort_coord &c, batches_t) { return none_t{c.on_done(0, 0, 5), c.on_written(0, 0)}; },
         [](cohort_coord &c, batches_t) { return c.on_done(0, 0, 5); }, "a second time", NULL},
        {"a batch done by a rank not given it", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t) { return c.on_done(1, 0, 5); }, "it was assigned to rank 0", NULL},
        {"an unknown batch done", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t) { return c.on_done(0, 9, 5); }, "no batch has that index", NULL},
        {"a negative index done", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t) { return c.on_done(0, -1, 5); }, "no batch has that index", NULL},
        {"a batch done by a rank out of range", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t) { return c.on_done(2, 0, 5); }, "is not one of the 2 ranks", NULL},
        {"a found batch not yet assigned, done", BOTH,
         [](cohort_coord &c, batches_t v) { return none_t{c.on_batch_found(v[2], NULL)}; },
         [](cohort_coord &c, batches_t) { return c.on_done(0, 2, 5); }, "it was not assigned yet", NULL},
        {"a batch written before it was done", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t) { return c.on_written(0, 0); }, "it was not placed", "it was not sent for"},
        {"a batch written before it was placed or sent for",
         // Neither: batch 0's length is unknown.
         BOTH, [](cohort_coord &c, batches_t) { return none_t{c.on_done(1, 1, 5)}; },
         [](cohort_coord &c, batches_t) { return c.on_written(1, 1); }, "it was not placed", "it was not sent for"},
        {"a batch written while an earlier batch's text is asked for", STREAM_MODE,
         [](cohort_coord &c, batches_t) { return none_t{c.on_done(0, 0, 5), c.on_done(1, 1, 5)}; },
         [](cohort_coord &c, batches_t) { return c.on_written(1, 1); }, "it was not sent for", NULL},
        {"a found batch not yet assigned, written", BOTH,
         [](cohort_coord &c, batches_t v) { return none_t{c.on_batch_found(v[2], NULL)}; },
         [](cohort_coord &c, batches_t) { return c.on_written(0, 2); }, "it was not placed", "it was not sent for"},
        {"a batch written twice", BOTH,
         [](cohort_coord &c, batches_t) { return none_t{c.on_done(0, 0, 5), c.on_written(0, 0)}; },
         [](cohort_coord &c, batches_t) { return c.on_written(0, 0); }, "a second time", NULL},
        {"a batch written twice while an earlier one is unwritten", FILE_MODE,
         [](cohort_coord &c, batches_t) { return none_t{c.on_done(0, 0, 5), c.on_done(1, 1, 5), c.on_written(1, 1)}; },
         [](cohort_coord &c, batches_t) { return c.on_written(1, 1); }, "a second time", NULL},
        {"a batch written by a rank that does not own it", BOTH,
         [](cohort_coord &c, batches_t) { return none_t{c.on_done(0, 0, 5)}; },
         [](cohort_coord &c, batches_t) { return c.on_written(1, 0); }, "it was assigned to rank 0", NULL},
        {"an unknown batch written", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t) { return c.on_written(0, 9); }, "no batch has that index", NULL},
        {"a negative index written", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t) { return c.on_written(0, -1); }, "no batch has that index", NULL},
        {"a batch written by a rank out of range", BOTH,
         [](cohort_coord &c, batches_t) { return none_t{c.on_done(0, 0, 5)}; },
         [](cohort_coord &c, batches_t) { return c.on_written(-1, 0); }, "is not one of the 2 ranks", NULL},
        {"a request while one is pending", BOTH,
         // Nothing to give: it waits.
         [](cohort_coord &c, batches_t) { return none_t{c.on_request(0)}; },
         [](cohort_coord &c, batches_t) { return c.on_request(0); }, "while its last request was pending", NULL},
        {"a request after no more", BOTH,
         [](cohort_coord &c, batches_t v) {
             return none_t{c.on_batch_found(v[2], NULL), c.on_scan_end(0, NULL),
                           c.on_request(0),    // batch 2
                           c.on_request(0)};   // no more
         },
         [](cohort_coord &c, batches_t) { return c.on_request(0); }, "after it was told there are no more", NULL},
        {"a rank out of range", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t) { return c.on_request(2); }, "is not one of the 2 ranks", NULL},
        {"a batch found out of order", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t v) { return c.on_batch_found(v[1], NULL); }, "where batch 2 was due", NULL},
        {"a batch found after the scan ended", BOTH,
         [](cohort_coord &c, batches_t) { return none_t{c.on_scan_end(0, NULL)}; },
         [](cohort_coord &c, batches_t v) { return c.on_batch_found(v[2], NULL); }, "after the scan ended", NULL},
        {"a batch found after the last batch", BOTH,
         // v[2].last is set.
         [](cohort_coord &c, batches_t v) { return none_t{c.on_batch_found(v[2], NULL)}; },
         [](cohort_coord &c, batches_t v) { return c.on_batch_found(after_last(v), NULL); },
         "after the batch that ended the input", NULL},
        {"a batch whose first read is not the running count", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t v) { return c.on_batch_found(altered(v, 0), NULL); }, "starting at read", NULL},
        {"a batch that does not start where the previous ended, 1st input", BOTH,
         [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t v) { return c.on_batch_found(altered(v, 1), NULL); },
         "not starting where the previous batch ended", NULL},
        {"a batch that does not start where the previous ended, 2nd input", BOTH,
         [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t v) { return c.on_batch_found(altered(v, 2), NULL); },
         "not starting where the previous batch ended", NULL},
        {"a batch with no reads", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t v) { return c.on_batch_found(altered(v, 3), NULL); }, "with no reads", NULL},
        {"a batch that ends before it starts, 1st input", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t v) { return c.on_batch_found(altered(v, 4), NULL); }, "ending before it starts",
         NULL},
        {"a batch that ends before it starts, 2nd input", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t v) { return c.on_batch_found(altered(v, 5), NULL); }, "ending before it starts",
         NULL},
        {"the scan ended twice", BOTH, [](cohort_coord &c, batches_t) { return none_t{c.on_scan_end(0, NULL)}; },
         [](cohort_coord &c, batches_t) { return c.on_scan_end(0, NULL); }, "the scan ended twice", NULL},
        {"a scan status of 1", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t) { return c.on_scan_end(1, NULL); }, "with status 1,", NULL},
        {"a scan status of -1", BOTH, [](cohort_coord &, batches_t) { return none_t{}; },
         [](cohort_coord &c, batches_t) { return c.on_scan_end(-1, NULL); }, "with status -1,", NULL},
        {"a length that overflows the output by one byte", BOTH,
         [](cohort_coord &c, batches_t) { return none_t{c.on_done(0, 0, UINT64_MAX - 200)}; },
         // The header is 100 bytes: 100 more would just fit.
         [](cohort_coord &c, batches_t) { return c.on_done(1, 1, 101); }, "overflows the output", NULL},
    };
    for (const case_t &t : cases) {
        for (int mode = 0; mode < 2; ++mode) {
            if (!(t.modes & (mode == 0 ? FILE_MODE : STREAM_MODE))) continue;
            INFO((mode == 0 ? "file mode: " : "stream mode: ") << t.name);
            // c gets the impossible event; ref, set up the same way, does not.
            cohort_coord c(2, 100, mode == 0), ref(2, 100, mode == 0);
            for (cohort_coord *x : {&c, &ref}) {
                REQUIRE(x->on_batch_found(b[0], NULL) == 0);
                REQUIRE(x->on_batch_found(b[1], NULL) == 0);
                REQUIRE(x->on_request(0) == 0);
                REQUIRE(x->on_request(1) == 0);
                for (const int rc : t.setup(*x, b)) REQUIRE(rc == 0);
            }
            CHECK(t.bad(c, b) == -1);
            CHECK(c.failed());
            const char *why = mode == 1 && t.why_stream != NULL ? t.why_stream : t.why;
            CHECK_MESSAGE(c.error().find(why) != std::string::npos, c.error());
            // The actions queued before stay queued, and the rejected event
            // queues none.
            const std::vector<coord_action_t> got = pop_all(c), want = pop_all(ref);
            REQUIRE(got.size() == want.size());
            for (size_t i = 0; i < got.size(); ++i)
                CHECK((got[i].kind == want[i].kind && got[i].rank == want[i].rank && got[i].index == want[i].index &&
                       got[i].offset == want[i].offset && got[i].len == want[i].len &&
                       same_desc(got[i].d, want[i].d) && got[i].message == want[i].message));
            // Stopped: every later event queues nothing.
            CHECK(c.on_request(0) == -1);
            CHECK(c.on_scan_end(0, NULL) == -1);
            CHECK(pop_all(c).empty());
        }
    }
}

TEST_CASE("a bad rank count or window is a caller bug")
{
    const int no_ranks = bwa_tests::run_in_child([] { cohort_coord c(0, 0, true); });
    CHECK(WIFSIGNALED(no_ranks));
    CHECK(WTERMSIG(no_ranks) == SIGABRT);
    const int bad_window = bwa_tests::run_in_child([] { cohort_coord c(2, 0, true, -1); });
    CHECK(WIFSIGNALED(bad_window));
    CHECK(WTERMSIG(bad_window) == SIGABRT);
}

} // TEST_SUITE
