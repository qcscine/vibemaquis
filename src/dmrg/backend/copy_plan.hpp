// Host planning shared by GPU copies and the offline measurement replay.
#pragma once
#include "dmrg/plan/memory.hpp"
#include "dmrg/plan/mix_plan.hpp"
#include "dmrg/plan/operand_homes.hpp"
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
namespace vibemaquis::copy_plan {
using plan::Word;
inline constexpr Word block_words = 9U;
// Rank `r`'s part of copying `blocks` from a state cut at `S` into one cut at `D`: blocks whose
// source and destination columns all lie on r are copied from its own slice (local); the rest go
// through staging: each source column (a block's source runs along `K` contiguous columns of
// `L` elements, `source ld` apart) moves from its owner to every rank holding a destination
// column of the block (send, receive: Exchange pieces), and r copies its destination columns
// from there (remote, sources rebased to the staging, ld L).
struct CopyRound {
    std::vector<Word> remote;
    std::vector<std::vector<Word>> send, receive;
    Word staging = 0;
};
struct CopyPlan {
    std::vector<Word> local;
    std::vector<std::vector<Word>> send, receive;
    bool direct = false;
    std::vector<CopyRound> rounds;
    Word staging = 0;
};
inline void append_piece(std::vector<Word>& list, Word from, Word n, Word to) {
    if (n == 0U)
        return;
    const auto k = list.size();
    if (k >= 3 && list[k - 3] + list[k - 2] == from && list[k - 1] + list[k - 2] == to)
        list[k - 2] += n;
    else
        list.insert(list.end(), {from, n, to});
}
inline CopyPlan plan_copy(const std::vector<Word>& blocks, const std::vector<Word>& S,
                          const std::vector<Word>& D, int r,
                          const plan::OperandHomes* homes = nullptr,
                          Word cap = plan::exchange_stage_cap) {
    if (homes != nullptr && !homes->empty()) {
        for (std::size_t q = 0; q < blocks.size(); q += block_words)
            if (blocks[q + 6] != 0U || blocks[q + 7] != plan::as_word(1.0))
                throw std::logic_error("home copies require unit scale and no transpose");
        CopyPlan out;
        out.direct = true;
        out.send.resize(D.size() - 1);
        out.receive.resize(D.size() - 1);
        for (std::size_t q = 0; q < blocks.size(); q += block_words) {
            const Word* b = blocks.data() + q;
            for (Word c = 0; c < b[5]; ++c)
                for (Word to = b[1] + c * b[3], end = to + b[4] * b[8]; to < end;) {
                    const int d = plan::owner(D, to);
                    const Word n = std::min(end, D[d + 1]) - to;
                    Word target = to - D[d];
                    homes->split(b[0] + c * b[2] + to - (b[1] + c * b[3]), n,
                                 [&](Word s, Word from, Word count) {
                                     if (s == Word(r))
                                         append_piece(out.send[d], from, count, target);
                                     if (d == r)
                                         append_piece(out.receive[s], from, count, target);
                                     target += count;
                                 });
                    to += n;
                }
        }
        return out;
    }
    const int R = int(S.size()) - 1;
    CopyPlan out;
    Word used = 0;
    std::vector<Word> stage_at(R, 0);
    const auto append = [&](const Word* b, int d0, int d1) {
        const bool transposed = b[6] != 0U;
        const Word K = transposed ? b[4] : b[5], L = (transposed ? b[5] : b[4]) * b[8];
        if (out.rounds.empty() || used + K * L > cap) {
            out.rounds.emplace_back();
            out.rounds.back().send.resize(R);
            out.rounds.back().receive.resize(R);
            std::fill(stage_at.begin(), stage_at.end(), 0);
            used = 0;
        }
        used += K * L;
        auto& round = out.rounds.back();
        const bool dense = b[2] == L;
        const Word runs = dense ? 1U : K, length = dense ? K * L : L;
        for (int d = d0; d <= d1; ++d) {
            const Word base = stage_at[d];
            stage_at[d] += K * L;
            if (d == r)
                round.remote.insert(round.remote.end(),
                                    {base, b[1], L, b[3], b[4], b[5], b[6], b[7], b[8]});
            for (Word k = 0; k < runs; ++k)
                for (Word a = b[0] + k * b[2], end = a + length, to = base + k * L; a < end;) {
                    const int e = plan::owner(S, a);
                    const Word stop = std::min(end, S[e + 1]);
                    if (e == r || d == r) {
                        auto& list = d == r ? round.receive[e] : round.send[d];
                        list.insert(list.end(), {a - S[e], stop - a, to});
                    }
                    to += stop - a;
                    a = stop;
                }
        }
        round.staging = stage_at[r];
        out.staging = std::max(out.staging, round.staging);
    };
    for (std::size_t q = 0; q + block_words <= blocks.size(); q += block_words) {
        const Word* b = blocks.data() + q;
        const bool transposed = b[6] != 0U;
        const Word K = transposed ? b[4] : b[5], L = (transposed ? b[5] : b[4]) * b[8];
        if (K == 0U || L == 0U)
            continue;
        const int s0 = plan::owner(S, b[0]), s1 = plan::owner(S, b[0] + (K - 1) * b[2] + L - 1);
        const int d0 = plan::owner(D, b[1]),
                  d1 = plan::owner(D, b[1] + (b[5] - 1) * b[3] + b[4] * b[8] - 1);
        if (s0 == s1 && d0 == d1 && s0 == d0) {
            if (r == s0)
                out.local.insert(out.local.end(),
                                 {b[0] - S[r], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8]});
        } else if (K * L <= cap) {
            append(b, d0, d1);
        } else {
            // Keep the original receivers even for tiles, preserving whole-block traffic.
            const Word members = transposed ? b[8] : 1U;
            const Word rows = transposed ? b[4] : b[4] * b[8];
            for (Word m = 0; m < members; ++m)
                for (Word i = 0; i < rows;) {
                    const Word h = std::min(rows - i, cap);
                    for (Word j = 0; j < b[5];) {
                        const Word w = std::min(b[5] - j, cap / h);
                        const Word tile[] = {b[0] + m * b[5] +
                                                 (transposed ? j + i * b[2] : i + j * b[2]),
                                             b[1] + m * b[4] + i + j * b[3],
                                             b[2],
                                             b[3],
                                             h,
                                             w,
                                             b[6],
                                             b[7],
                                             1U};
                        append(tile, d0, d1);
                        j += w;
                    }
                    i += h;
                }
        }
    }
    return out;
}

struct ExchangePlan {
    struct Batch {
        std::vector<Word> pack, unpack;           // three words per piece
        std::vector<Word> send_count, recv_count; // per rank, within the batch
    };
    std::vector<Batch> batches;
    std::vector<Word> self;
    Word cap = 0;
    Word moved = 0; // elements received from other ranks

    // Pieces of `list` in batch k: [k cap, (k + 1) cap) of its running offset; f(batch, from,
    // elements, to, offset in slot).
    template <class F>
    static void cut(const std::vector<Word>& list, Word cap, F&& f) {
        Word at = 0;
        for (std::size_t q = 0; q + 3 <= list.size(); q += 3)
            for (Word done = 0; done < list[q + 1];) {
                const Word k = at / cap, room = (k + 1) * cap - at;
                const Word n = std::min(room, list[q + 1] - done);
                f(k, list[q] + done, n, list[q + 2] + done, at - k * cap);
                done += n;
                at += n;
            }
    }
    // send[e]: pieces to rank e; receive[e]: pieces from rank e (receive[rank]: the copies).
    // Fixed peer colors per batch, with a slot per color in each direction. The symmetric color
    // (rank + peer) % R gives each rank at most one peer per color, at both ends.
    static Word slot(int rank, int peer, int R) {
        return Word((rank + peer) % R) % plan::exchange_peer_slots;
    }
    void plan(int rank, int R, const std::vector<std::vector<Word>>& send,
              const std::vector<std::vector<Word>>& receive, Word cap_elements) {
        cap = cap_elements;
        const auto batch = [&](Word k) -> Batch& {
            while (batches.size() <= k) {
                batches.emplace_back();
                batches.back().send_count.assign(R, 0);
                batches.back().recv_count.assign(R, 0);
            }
            return batches[k];
        };
        for (int e = 0; e < R; ++e) {
            if (e == rank)
                continue;
            cut(send[e], cap, [&](Word k, Word from, Word n, Word, Word slot) {
                auto& b = batch(
                    k * ((Word(R) + plan::exchange_peer_slots - 1U) / plan::exchange_peer_slots) +
                    Word((rank + e) % R) / plan::exchange_peer_slots);
                b.pack.insert(b.pack.end(), {from, n, ExchangePlan::slot(rank, e, R) * cap + slot});
                b.send_count[e] += n;
            });
            cut(receive[e], cap, [&](Word k, Word, Word n, Word to, Word slot) {
                auto& b = batch(
                    k * ((Word(R) + plan::exchange_peer_slots - 1U) / plan::exchange_peer_slots) +
                    Word((rank + e) % R) / plan::exchange_peer_slots);
                b.unpack.insert(b.unpack.end(),
                                {ExchangePlan::slot(rank, e, R) * cap + slot, n, to});
                b.recv_count[e] += n;
                moved += n;
            });
        }
        cut(receive[rank], ~Word{0} / 2, [&](Word, Word from, Word n, Word to, Word) {
            self.insert(self.end(), {from, n, to});
        });
    }
    [[nodiscard]] Word sent() const { // elements sent to other ranks
        Word n = 0;
        for (const auto& b : batches)
            for (const Word c : b.send_count)
                n += c;
        return n;
    }
    [[nodiscard]] Word received() const { // elements written into the target, copies included
        Word n = moved;
        for (std::size_t q = 0; q + 3 <= self.size(); q += 3)
            n += self[q + 1];
        return n;
    }
};

// All descriptors of one copy, serialized once on the host. Each chunk overwrites the same
// device words; CUB copies on the same stream also share one scratch region.
struct CopyTables {
    static constexpr Word tile = 32U;
    struct Blocks {
        Word offset = 0, rows = 0, tiles = 0;
    };
    struct Chunk {
        ExchangePlan exchange;
        Blocks blocks;
        Word begin = 0, words = 0;
    };
    std::vector<Word> words;
    Blocks local;
    Word local_words = 0, device_words = 0, max_pieces = 0;
    Word received_elements = 0, received_pieces = 0;
    std::vector<Chunk> chunks;

    CopyTables(const CopyPlan& cp, int rank, int ranks, Word cap = plan::exchange_stage_cap) {
        local = blocks(cp.local, 0);
        local_words = device_words = words.size();
        chunks.reserve(cp.rounds.size());
        for (const auto& round : cp.rounds) {
            auto& chunk = chunks.emplace_back();
            chunk.begin = words.size();
            chunk.exchange.plan(rank, ranks, round.send, round.receive, cap);
            for (const auto& batch : chunk.exchange.batches) {
                pieces(batch.pack);
                pieces(batch.unpack);
            }
            pieces(chunk.exchange.self);
            chunk.blocks = blocks(round.remote, chunk.begin);
            chunk.words = words.size() - chunk.begin;
            device_words = std::max(device_words, chunk.words);
            received_elements += chunk.exchange.moved;
            for (int e = 0; e < ranks; ++e)
                if (e != rank)
                    received_pieces += round.receive[e].size() / 3U;
        }
    }

private:
    void pieces(const std::vector<Word>& list) {
        max_pieces = std::max<Word>(max_pieces, list.size() / 3U);
        words.insert(words.end(), list.begin(), list.end());
    }
    Blocks blocks(const std::vector<Word>& table, Word begin) {
        Blocks out{Word(words.size()) - begin, Word(table.size()) / block_words, 0};
        if (out.rows == 0U)
            return out;
        std::vector<Word> first(out.rows + 1U, 0);
        for (Word q = 0; q < out.rows; ++q) {
            const auto* b = table.data() + q * block_words;
            const Word cols = (b[5] + tile - 1U) / tile;
            first[q + 1U] = first[q] + (b[6] == 0U ? (b[4] * b[8] + tile - 1U) / tile * cols
                                                   : b[8] * ((b[4] + tile - 1U) / tile) * cols);
        }
        out.tiles = first.back();
        if (out.tiles >= (Word{1} << 31U))
            throw std::runtime_error(
                "copy_blocks: tiles beyond one grid: " + std::to_string(out.tiles) + " tiles for " +
                std::to_string(out.rows) + " blocks, limit " + std::to_string(Word{1} << 31U) +
                " (exclusive)");
        words.insert(words.end(), table.begin(), table.end());
        words.insert(words.end(), first.begin(), first.end());
        return out;
    }
};

// The range [at, at + n) of a state cut at `cuts`, as pieces per owning rank: (offset in the
// owner's slice, elements, `to` running on).
inline void split_by_owner(const std::vector<Word>& cuts, Word at, Word n, Word to,
                           std::vector<std::vector<Word>>& pieces) {
    for (const Word end = at + n; at < end;) {
        const auto e =
            std::size_t(std::upper_bound(cuts.begin(), cuts.end(), at) - cuts.begin()) - 1;
        const Word stop = std::min(end, cuts[e + 1]);
        pieces[e].insert(pieces[e].end(), {at - cuts[e], stop - at, to});
        to += stop - at;
        at = stop;
    }
}

inline void split_source(const std::vector<Word>& cuts, const plan::OperandHomes& homes, Word from,
                         Word elements, Word to, std::vector<std::vector<Word>>& need) {
    if (homes.empty()) {
        split_by_owner(cuts, from, elements, to, need);
        return;
    }
    homes.split(from, elements, [&](Word rank, Word offset, Word n) {
        append_piece(need[rank], offset, n, to);
        to += n;
    });
}

inline void unread_needs(const plan::OperandHomes& homes, const std::vector<Word>& cuts,
                         Word receiver, std::vector<std::vector<Word>>& need) {
    for (Word s = 0; s < homes.slabs.size() / 6; ++s) {
        const Word* sl = homes.slabs.data() + s * 6;
        for (Word m = 0; m < sl[4]; ++m) {
            const auto& b = homes.blocks[homes.block_first[s] + m];
            if (!b.unread || b.rank != receiver)
                continue;
            for (Word c = 0; c < sl[3]; ++c)
                split_by_owner(cuts, sl[5] + sl[2] * (m + sl[4] * c), sl[2], b.offset + c * b.ld,
                               need);
        }
    }
}

} // namespace vibemaquis::copy_plan
