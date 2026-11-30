#include "ai/TacticalAnalyzer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <utility>

TacticalAnalysisResult TacticalAnalyzer::analyze(
    const float* ptr,
    int channels,
    int h,
    int w,
    bool isAlive,
    int px,
    int py,
    bool hasRing,
    bool hasHammer,
    int bombRadius,
    int availBombs,
    int speedLevel,
    int curCooldown
) {
    const int hw = h * w;
    TacticalAnalysisResult res;
    res.reachMap.assign(static_cast<size_t>(hw), 0.0f);
    res.bombMap.assign(static_cast<size_t>(hw), 0.0f);
    res.px = px;
    res.py = py;

    if (!isAlive || px < 0 || px >= w || py < 0 || py >= h) {
        return res;
    }

    float* reach_map = res.reachMap.data();
    float* bomb_map = res.bombMap.data();

    const float* ch_solid = ptr + 0 * hw;
    const float* ch_breakable = ptr + 1 * hw;
    const float* ch_bombs = ptr + 2 * hw;
    const float* ch_danger = ptr + 3 * hw;
    const float* ch_flames = ptr + 4 * hw;
    const float* ch_powerups = ptr + 5 * hw;
    const float* ch_enemies = ptr + 7 * hw;

    std::vector<uint8_t> solid(hw, 0);
    std::vector<uint8_t> breakable(hw, 0);
    std::vector<uint8_t> bombs(hw, 0);
    std::vector<uint8_t> flames(hw, 0);
    std::vector<uint8_t> useful_powerups(hw, 0);
    std::vector<uint8_t> enemies(hw, 0);
    std::vector<std::pair<int, int>> en_all;
    int active_bombs_count = 0;
    int local_active_bombs = 0;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int idx = y * w + x;
            solid[idx] = ch_solid[idx] > 0.0f;
            breakable[idx] = ch_breakable[idx] > 0.0f;
            bombs[idx] = ch_bombs[idx] > 0.0f;
            if (bombs[idx]) {
                active_bombs_count++;
                if (std::abs(x - px) + std::abs(y - py) <= bombRadius + 3) {
                    local_active_bombs++;
                }
            }
            flames[idx] = ch_flames[idx] > 0.0f;
            enemies[idx] = ch_enemies[idx] > 0.0f;
            if (enemies[idx]) {
                en_all.emplace_back(x, y);
            }
            if (channels >= 17) {
                bool u = (ptr[10 * hw + idx] > 0.0f) ||
                         (ptr[12 * hw + idx] > 0.0f) ||
                         (ptr[11 * hw + idx] > 0.0f && speedLevel < 2) ||
                         (ptr[13 * hw + idx] > 0.0f && !hasHammer) ||
                         (ptr[14 * hw + idx] > 0.0f && !hasRing);
                useful_powerups[idx] = u ? 1 : 0;
            } else {
                useful_powerups[idx] = ch_powerups[idx] > 0.0f ? 1 : 0;
            }
        }
    }

    const int p_idx = py * w + px;
    const bool in_danger = ch_danger[p_idx] > 0.0f;
    const int move_cd = std::max(4, 6 - std::clamp(speedLevel, 0, 2));
    const int init_wait = std::max(0, curCooldown - 1);
    const int post_bomb_wait = std::max(0, curCooldown - 2);

    std::vector<int> base_tte(hw, 9999);
    for (int i = 0; i < hw; ++i) {
        if (flames[i] || ch_danger[i] >= 0.995f) {
            base_tte[i] = 0;
        } else if (ch_danger[i] > 0.0f) {
            base_tte[i] = std::max(1, static_cast<int>(std::lround((1.0f - ch_danger[i]) * 100.0f)));
        }
    }

    constexpr int ACT_IDS[4] = {1, 2, 3, 4};
    constexpr int DX[4] = {0, 0, -1, 1};
    constexpr int DY[4] = {-1, 1, 0, 0};

    auto can_push_bomb_in_dir = [&](int dx, int dy) -> bool {
        if (!hasHammer || (dx == 0 && dy == 0) || bombs[p_idx]) return false;
        int bx = px + dx, by = py + dy;
        int dest_x = bx + dx, dest_y = by + dy;
        if (bx < 0 || bx >= w || by < 0 || by >= h || dest_x < 0 || dest_x >= w || dest_y < 0 || dest_y >= h) {
            return false;
        }
        if (!bombs[by * w + bx]) return false;
        int d_idx = dest_y * w + dest_x;
        if (solid[d_idx] || breakable[d_idx] || bombs[d_idx] || flames[d_idx] || enemies[d_idx]) {
            return false;
        }
        return true;
    };

    auto has_enemy_push_target_in_dir = [&](int dx, int dy) -> bool {
        int cur_x = px + dx;
        int cur_y = py + dy;
        for (int step = 1; step <= 8; ++step) {
            int nx = cur_x + dx * step;
            int ny = cur_y + dy * step;
            if (nx < 0 || nx >= w || ny < 0 || ny >= h) break;
            int n_idx = ny * w + nx;
            if (solid[n_idx] || breakable[n_idx] || bombs[n_idx]) break;
            if (enemies[n_idx]) return true;
            int px1 = nx + dy, py1 = ny + dx;
            if (px1 >= 0 && px1 < w && py1 >= 0 && py1 < h && enemies[py1 * w + px1]) return true;
            int px2 = nx - dy, py2 = ny - dx;
            if (px2 >= 0 && px2 < w && py2 >= 0 && py2 < h && enemies[py2 * w + px2]) return true;
        }
        return false;
    };

    std::vector<uint8_t> passable(hw, 0);
    for (int i = 0; i < hw; ++i) {
        if (hasRing) {
            passable[i] = !(solid[i] || breakable[i] || flames[i]);
        } else {
            passable[i] = !(solid[i] || breakable[i] || bombs[i] || flames[i]);
        }
    }
    if (hasRing && hasHammer && !bombs[p_idx]) {
        for (int dir = 0; dir < 4; ++dir) {
            if (can_push_bomb_in_dir(DX[dir], DY[dir])) {
                passable[(py + DY[dir]) * w + (px + DX[dir])] = 0;
            }
        }
    }

    std::vector<int> dist(hw, -1);
    std::vector<int> first_action(hw, 0);
    std::vector<int> qx(hw);
    std::vector<int> qy(hw);
    int q_head = 0, q_tail = 0;

    qx[q_tail] = px;
    qy[q_tail] = py;
    q_tail++;
    dist[p_idx] = 0;
    reach_map[p_idx] = (ch_danger[p_idx] == 0.0f) ? 1.0f : 0.2f;

    std::vector<int> valid_moves = {0};
    int escape_action = 0;
    int min_safe_dist = 999;

    while (q_head < q_tail) {
        int cx = qx[q_head];
        int cy = qy[q_head];
        q_head++;
        int c_idx = cy * w + cx;
        int d = dist[c_idx];
        if (d >= 26) continue;

        for (int dir = 0; dir < 4; ++dir) {
            int act_id = ACT_IDS[dir];
            int nx = cx + DX[dir];
            int ny = cy + DY[dir];
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                int n_idx = ny * w + nx;
                if (dist[n_idx] == -1 && passable[n_idx]) {
                    int next_d = d + 1;
                    int tile_tte = base_tte[n_idx];
                    if (!in_danger && tile_tte < 9999) continue;
                    if (in_danger) {
                        if (d == 0 && base_tte[p_idx] <= init_wait) continue;
                        if (tile_tte < 9999 && tile_tte <= init_wait + next_d * move_cd) continue;
                    }

                    dist[n_idx] = next_d;
                    int fa = (d == 0) ? act_id : first_action[c_idx];
                    first_action[n_idx] = fa;
                    if (d == 0) {
                        valid_moves.push_back(act_id);
                    }
                    if (tile_tte == 9999) {
                        reach_map[n_idx] = std::max(0.1f, 1.0f - static_cast<float>(next_d) / 26.0f);
                        if (next_d < min_safe_dist) {
                            min_safe_dist = next_d;
                            escape_action = fa;
                        }
                    } else {
                        reach_map[n_idx] = 0.15f;
                    }
                    qx[q_tail] = nx;
                    qy[q_tail] = ny;
                    q_tail++;
                }
            }
        }
    }

    std::vector<int> blast_stamp(hw, 0);
    std::vector<int> sim_tte_stamp(hw, 0);
    std::vector<int> sim_tte_val(hw, 9999);
    std::vector<int> bfs_stamp(hw, 0);
    std::vector<int> bfs_dist(hw, 0);
    std::vector<int> bqx(hw);
    std::vector<int> bqy(hw);
    int cur_blast_id = 0;
    int cur_sim_id = 0;
    int cur_bfs_id = 0;

    std::vector<int> safe_escape_moves;
    if (in_danger && base_tte[p_idx] > init_wait) {
        int best_escape_dist = 999;
        for (int dir = 0; dir < 4; ++dir) {
            int act_id = ACT_IDS[dir];
            int sx = px + DX[dir];
            int sy = py + DY[dir];
            if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
            int s_idx = sy * w + sx;
            if (!passable[s_idx]) continue;
            if (base_tte[s_idx] == 9999) {
                safe_escape_moves.push_back(act_id);
                if (1 < best_escape_dist) {
                    best_escape_dist = 1;
                    escape_action = act_id;
                }
                continue;
            }
            if (base_tte[s_idx] <= init_wait + move_cd) continue;

            int sid = ++cur_bfs_id;
            int head = 0, tail = 0;
            bfs_stamp[p_idx] = sid;
            bfs_stamp[s_idx] = sid;
            bfs_dist[s_idx] = 1;
            bqx[tail] = sx;
            bqy[tail] = sy;
            tail++;

            int found_dist = -1;
            while (head < tail && found_dist < 0) {
                int cx = bqx[head];
                int cy = bqy[head];
                head++;
                int cd = bfs_dist[cy * w + cx];
                if (cd >= 16) continue;
                for (int nd = 0; nd < 4; ++nd) {
                    int nx = cx + DX[nd];
                    int ny = cy + DY[nd];
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                    int n_idx = ny * w + nx;
                    if (bfs_stamp[n_idx] == sid || !passable[n_idx]) continue;
                    int next_d = cd + 1;
                    int n_tte = base_tte[n_idx];
                    if (n_tte == 9999) {
                        found_dist = next_d;
                        break;
                    }
                    if (n_tte > init_wait + next_d * move_cd) {
                        bfs_stamp[n_idx] = sid;
                        bfs_dist[n_idx] = next_d;
                        bqx[tail] = nx;
                        bqy[tail] = ny;
                        tail++;
                    }
                }
            }
            if (found_dist > 0) {
                safe_escape_moves.push_back(act_id);
                if (found_dist < best_escape_dist) {
                    best_escape_dist = found_dist;
                    escape_action = act_id;
                }
            }
        }
    }

    std::vector<int> safe_transit_moves;
    if (!in_danger) {
        const int min_transit_tte = init_wait + 2 * move_cd + 6;
        for (int dir = 0; dir < 4; ++dir) {
            int act_id = ACT_IDS[dir];
            int sx = px + DX[dir];
            int sy = py + DY[dir];
            if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
            int s_idx = sy * w + sx;
            if (!passable[s_idx]) continue;
            int s_tte = base_tte[s_idx];
            if (s_tte < 9999 && s_tte > min_transit_tte) {
                safe_transit_moves.push_back(act_id);
            }
        }
    }

    std::vector<int> push_actions;
    std::vector<int> tactical_push_actions;
    if (hasHammer && !bombs[p_idx]) {
        bool trapped_without_walk_escape = (in_danger && safe_escape_moves.empty() && escape_action == 0);
        for (int dir = 0; dir < 4; ++dir) {
            int act_id = ACT_IDS[dir];
            int dx = DX[dir], dy = DY[dir];
            if (can_push_bomb_in_dir(dx, dy)) {
                push_actions.push_back(act_id);
                if (std::find(valid_moves.begin(), valid_moves.end(), act_id) == valid_moves.end()) {
                    valid_moves.push_back(act_id);
                }
                if (trapped_without_walk_escape || has_enemy_push_target_in_dir(dx, dy)) {
                    tactical_push_actions.push_back(act_id);
                    bomb_map[(py + dy) * w + (px + dx)] = 1.0f;
                }
                if (trapped_without_walk_escape) {
                    if (std::find(safe_escape_moves.begin(), safe_escape_moves.end(), act_id) == safe_escape_moves.end()) {
                        safe_escape_moves.push_back(act_id);
                    }
                    if (escape_action == 0) {
                        escape_action = act_id;
                    }
                }
            }
        }
    }
    const bool can_push_bomb_now = !push_actions.empty();

    auto mark_blast_zone = [&](int bx, int by, int radius) -> int {
        int bid = ++cur_blast_id;
        blast_stamp[by * w + bx] = bid;
        for (int dir = 0; dir < 4; ++dir) {
            int dx = DX[dir], dy = DY[dir];
            for (int r = 1; r <= radius; ++r) {
                int nx = bx + dx * r;
                int ny = by + dy * r;
                if (nx < 0 || nx >= w || ny < 0 || ny >= h) break;
                int n_idx = ny * w + nx;
                if (solid[n_idx]) break;
                blast_stamp[n_idx] = bid;
                if (breakable[n_idx] || bombs[n_idx]) break;
            }
        }
        return bid;
    };

    auto has_escape_if_bomb_at = [&](int bx, int by, int radius) -> bool {
        int start_idx = by * w + bx;
        int t_hyp = std::min(90, base_tte[start_idx]);
        if (t_hyp <= 1 + post_bomb_wait) {
            return false;
        }

        int sim_id = ++cur_sim_id;
        auto get_sim_tte = [&](int idx) -> int {
            return (sim_tte_stamp[idx] == sim_id) ? sim_tte_val[idx] : base_tte[idx];
        };
        auto set_min_sim_tte = [&](int idx, int val) {
            int cur_v = get_sim_tte(idx);
            if (val < cur_v) {
                sim_tte_stamp[idx] = sim_id;
                sim_tte_val[idx] = val;
            }
        };

        struct ChainNode { int x; int y; int rad; int tte; };
        ChainNode chain_q[32];
        int cq_head = 0, cq_tail = 0;
        chain_q[cq_tail++] = {bx, by, radius, t_hyp};
        set_min_sim_tte(start_idx, t_hyp);

        while (cq_head < cq_tail) {
            ChainNode cn = chain_q[cq_head++];
            for (int dir = 0; dir < 4; ++dir) {
                int dx = DX[dir], dy = DY[dir];
                for (int r = 1; r <= cn.rad; ++r) {
                    int nx = cn.x + dx * r;
                    int ny = cn.y + dy * r;
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) break;
                    int n_idx = ny * w + nx;
                    if (solid[n_idx]) break;
                    int prev_tte = get_sim_tte(n_idx);
                    set_min_sim_tte(n_idx, cn.tte);
                    if (bombs[n_idx]) {
                        if (cn.tte < prev_tte && cq_tail < 32) {
                            chain_q[cq_tail++] = {nx, ny, std::max(radius, 4), cn.tte};
                        }
                        break;
                    }
                    if (breakable[n_idx]) break;
                }
            }
        }

        int max_search_steps = std::min(16, std::max(6, radius + 4));
        int sid = ++cur_bfs_id;
        int head = 0, tail = 0;
        bfs_stamp[start_idx] = sid;
        bfs_dist[start_idx] = 0;
        bqx[tail] = bx;
        bqy[tail] = by;
        tail++;

        while (head < tail) {
            int cx = bqx[head];
            int cy = bqy[head];
            head++;
            int cd = bfs_dist[cy * w + cx];
            if (cd >= max_search_steps) continue;

            for (int dir = 0; dir < 4; ++dir) {
                int nx = cx + DX[dir];
                int ny = cy + DY[dir];
                if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                int n_idx = ny * w + nx;
                if (bfs_stamp[n_idx] == sid || !passable[n_idx]) continue;

                int next_d = cd + 1;
                int tile_tte = get_sim_tte(n_idx);
                if (tile_tte == 9999) {
                    return true;
                }
                if (tile_tte > 1 + post_bomb_wait + next_d * move_cd) {
                    bfs_stamp[n_idx] = sid;
                    bfs_dist[n_idx] = next_d;
                    bqx[tail] = nx;
                    bqy[tail] = ny;
                    tail++;
                }
            }
        }
        return false;
    };

    auto count_enemy_safe_tiles = [&](int ex, int ey, int sim_bx, int sim_by, int bid, int max_steps) -> int {
        int sid = ++cur_bfs_id;
        int head = 0, tail = 0;
        int e_idx = ey * w + ex;
        bfs_stamp[e_idx] = sid;
        bfs_dist[e_idx] = 0;
        bqx[tail] = ex;
        bqy[tail] = ey;
        tail++;

        int safe_tiles = 0;
        if (ch_danger[e_idx] == 0.0f && (bid < 0 || blast_stamp[e_idx] != bid)) {
            safe_tiles++;
        }

        while (head < tail) {
            int cx = bqx[head];
            int cy = bqy[head];
            head++;
            int cd = bfs_dist[cy * w + cx];
            if (cd >= max_steps) continue;

            for (int dir = 0; dir < 4; ++dir) {
                int nx = cx + DX[dir];
                int ny = cy + DY[dir];
                if (nx < 0 || nx >= w || ny < 0 || ny >= h) continue;
                int n_idx = ny * w + nx;
                if (bfs_stamp[n_idx] == sid) continue;
                if (solid[n_idx] || breakable[n_idx] || bombs[n_idx] || flames[n_idx] ||
                    (sim_bx == nx && sim_by == ny) || (nx == px && ny == py)) {
                    continue;
                }
                if (ch_danger[n_idx] >= 0.88f) continue;
                bfs_stamp[n_idx] = sid;
                bfs_dist[n_idx] = cd + 1;
                if (ch_danger[n_idx] == 0.0f && (bid < 0 || blast_stamp[n_idx] != bid)) {
                    safe_tiles++;
                }
                bqx[tail] = nx;
                bqy[tail] = ny;
                tail++;
            }
        }
        return safe_tiles;
    };

    std::vector<std::pair<int, int>> enemy_coords;
    std::vector<int> enemy_base_safe;
    int total_enemy_safe_tiles = 0;
    int trapped_enemies_count = 0;

    for (const auto& ec : en_all) {
        int ex = ec.first, ey = ec.second;
        if (can_push_bomb_now || (std::abs(ex - px) + std::abs(ey - py) <= bombRadius + 5)) {
            enemy_coords.push_back(ec);
            int sc = count_enemy_safe_tiles(ex, ey, -1, -1, -1, 6);
            enemy_base_safe.push_back(sc);
            total_enemy_safe_tiles += sc;
            if (sc == 0) trapped_enemies_count++;
        }
    }

    auto evaluate_enemy_compression_at = [&](int bx, int by, int radius, int& out_compressed, bool& out_traps, bool& out_pins) {
        out_compressed = 0;
        out_traps = false;
        out_pins = false;
        if (enemy_coords.empty()) return;

        bool has_nearby = false;
        for (const auto& ec : enemy_coords) {
            if (std::abs(ec.first - bx) + std::abs(ec.second - by) <= radius + 2) {
                has_nearby = true;
                break;
            }
        }
        if (!has_nearby) return;

        int bid = mark_blast_zone(bx, by, radius);
        for (size_t i = 0; i < enemy_coords.size(); ++i) {
            int ex = enemy_coords[i].first;
            int ey = enemy_coords[i].second;
            if (std::abs(ex - bx) + std::abs(ey - by) > radius + 2) continue;
            int before_sc = enemy_base_safe[i];
            int after_sc = count_enemy_safe_tiles(ex, ey, bx, by, bid, 6);
            int diff = std::max(0, before_sc - after_sc);
            out_compressed += diff;
            if (before_sc > 0 && after_sc == 0) {
                out_traps = true;
                out_pins = true;
            } else if (diff >= 2 && after_sc <= 2) {
                out_pins = true;
            }
        }
    };

    auto count_targets_at = [&](int bx, int by, int radius, int& out_t, int& out_et, int& out_comp, bool& out_trap) {
        out_t = 0;
        out_et = 0;
        for (int dir = 0; dir < 4; ++dir) {
            int dx = DX[dir], dy = DY[dir];
            for (int r = 1; r <= radius; ++r) {
                int nx = bx + dx * r;
                int ny = by + dy * r;
                if (nx < 0 || nx >= w || ny < 0 || ny >= h) break;
                int n_idx = ny * w + nx;
                if (solid[n_idx]) break;
                if (enemies[n_idx]) {
                    out_t += 3;
                    out_et += 1;
                }
                if (breakable[n_idx]) {
                    out_t += 1;
                    break;
                }
            }
        }
        if (enemies[by * w + bx]) {
            out_t += 3;
            out_et += 1;
        }

        bool pins_enemy = false;
        evaluate_enemy_compression_at(bx, by, radius, out_comp, out_trap, pins_enemy);
        if (out_trap) {
            out_t += 5;
            out_et = std::max(out_et, 1);
        } else if (pins_enemy) {
            out_t += std::min(4, out_comp);
            out_et = std::max(out_et, 1);
        }

        if (out_et == 0 && hasHammer && !en_all.empty()) {
            for (int dir = 0; dir < 4; ++dir) {
                int dx = DX[dir], dy = DY[dir];
                for (int r = 2; r <= 6; ++r) {
                    int nx = bx + dx * r;
                    int ny = by + dy * r;
                    if (nx < 0 || nx >= w || ny < 0 || ny >= h) break;
                    int n_idx = ny * w + nx;
                    if (solid[n_idx] || breakable[n_idx]) break;
                    if (enemies[n_idx]) {
                        out_t += 2;
                        out_et += 1;
                        break;
                    }
                }
            }
        }
    };

    const bool can_place_bomb = (availBombs > 0) && (!bombs[p_idx]);
    const bool safe_escape_here = can_place_bomb && has_escape_if_bomb_at(px, py, bombRadius);
    int targets_here = 0, enemy_targets_here = 0, compressed_here = 0;
    bool trap_bomb_here = false;
    if (safe_escape_here) {
        count_targets_at(px, py, bombRadius, targets_here, enemy_targets_here, compressed_here, trap_bomb_here);
    }
    if (safe_escape_here && targets_here > 0) {
        if (trap_bomb_here) {
            bomb_map[p_idx] = 1.0f;
        } else {
            bomb_map[p_idx] = std::min(1.0f, (targets_here + enemy_targets_here * 2 + compressed_here * 0.5f) / 5.0f);
        }
    }

    std::vector<BombSiteInfo> bombing_sites;
    std::vector<std::pair<int, int>> reach_tiles;
    for (int ry = 0; ry < h; ++ry) {
        for (int rx = 0; rx < w; ++rx) {
            int r_idx = ry * w + rx;
            if (dist[r_idx] >= 0 && ch_danger[r_idx] == 0.0f && !bombs[r_idx]) {
                reach_tiles.emplace_back(rx, ry);
                if (rx == px && ry == py) continue;
                if (has_escape_if_bomb_at(rx, ry, bombRadius)) {
                    int t = 0, et = 0, comp_t = 0;
                    bool trap_t = false;
                    count_targets_at(rx, ry, bombRadius, t, et, comp_t, trap_t);
                    if (t > 0) {
                        float bomb_score = trap_t ? 1.0f : std::min(0.9f, (t + et * 2 + comp_t * 0.5f) / 5.0f);
                        bomb_map[r_idx] = std::max(bomb_map[r_idx], bomb_score);
                        bombing_sites.push_back({dist[r_idx], rx, ry, t, et, comp_t, trap_t});
                    }
                }
            }
        }
    }

    auto site_key = [&](const BombSiteInfo& s) {
        int is_enemy_attack = (s.trap || s.enemyTargets > 0) ? 0 : 1;
        int is_not_trap = s.trap ? 0 : 1;
        float en_md = 0.0f;
        if (!en_all.empty()) {
            int min_md = 9999;
            for (const auto& ec : en_all) {
                min_md = std::min(min_md, std::abs(ec.first - s.bx) + std::abs(ec.second - s.by));
            }
            en_md = static_cast<float>(min_md);
        }
        float score = static_cast<float>(s.dist) + (is_enemy_attack == 1 ? 0.65f * en_md : -0.3f * s.compressed);
        return std::make_tuple(is_enemy_attack, is_not_trap, score);
    };

    std::stable_sort(bombing_sites.begin(), bombing_sites.end(), [&](const BombSiteInfo& a, const BombSiteInfo& b) {
        return site_key(a) < site_key(b);
    });

    std::vector<BombSiteInfo> enemy_bombing_sites;
    for (const auto& s : bombing_sites) {
        if (s.trap || s.enemyTargets > 0) {
            enemy_bombing_sites.push_back(s);
        }
    }

    int closest_pu_d = 999;
    int closest_pu_x = -1, closest_pu_y = -1;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int idx = y * w + x;
            if (useful_powerups[idx] && dist[idx] > 0 && ch_danger[idx] == 0.0f) {
                if (dist[idx] < closest_pu_d) {
                    closest_pu_d = dist[idx];
                    closest_pu_x = x;
                    closest_pu_y = y;
                }
            }
        }
    }

    std::vector<std::tuple<int, int, int>> reach_en;
    for (const auto& ec : en_all) {
        int d_e = dist[ec.second * w + ec.first];
        if (d_e >= 0) {
            reach_en.emplace_back(d_e, ec.first, ec.second);
        }
    }
    std::stable_sort(reach_en.begin(), reach_en.end(), [](const auto& a, const auto& b) {
        return std::get<0>(a) < std::get<0>(b);
    });

    int hunt_action = 0;
    if (!in_danger) {
        if ((enemy_targets_here > 0 || trap_bomb_here) && safe_escape_here) {
            hunt_action = 0;
        } else if (!tactical_push_actions.empty()) {
            hunt_action = tactical_push_actions[0];
        } else if (!enemy_bombing_sites.empty() && enemy_bombing_sites[0].dist <= 8) {
            hunt_action = first_action[enemy_bombing_sites[0].by * w + enemy_bombing_sites[0].bx];
        } else if (closest_pu_x >= 0 && closest_pu_d <= 3) {
            hunt_action = first_action[closest_pu_y * w + closest_pu_x];
        } else if (!reach_en.empty()) {
            hunt_action = first_action[std::get<2>(reach_en[0]) * w + std::get<1>(reach_en[0])];
        } else if (!enemy_bombing_sites.empty()) {
            hunt_action = first_action[enemy_bombing_sites[0].by * w + enemy_bombing_sites[0].bx];
        } else if (targets_here > 0 && safe_escape_here) {
            hunt_action = 0;
        } else if (!bombing_sites.empty()) {
            hunt_action = first_action[bombing_sites[0].by * w + bombing_sites[0].bx];
        } else if (closest_pu_x >= 0) {
            hunt_action = first_action[closest_pu_y * w + closest_pu_x];
        } else if (!en_all.empty()) {
            int best_rx = px, best_ry = py;
            int min_m_dist = 999;
            for (const auto& rt : reach_tiles) {
                int rx = rt.first, ry = rt.second;
                int m_d = 999;
                for (const auto& ec : en_all) {
                    m_d = std::min(m_d, std::abs(ec.first - rx) + std::abs(ec.second - ry));
                }
                if (m_d < min_m_dist) {
                    min_m_dist = m_d;
                    best_rx = rx;
                    best_ry = ry;
                }
            }
            if (best_rx != px || best_ry != py) {
                hunt_action = first_action[best_ry * w + best_rx];
            }
        }
    }

    int safe_reachable_count = 0;
    for (int i = 0; i < hw; ++i) {
        if (dist[i] >= 0 && ch_danger[i] == 0.0f) {
            safe_reachable_count++;
        }
    }

    float phi = 0.0f;
    bool enemy_in_zoning_range = false;
    if (!en_all.empty()) {
        int min_en_manhattan = 999;
        for (const auto& ec : en_all) {
            min_en_manhattan = std::min(min_en_manhattan, std::abs(ec.first - px) + std::abs(ec.second - py));
        }
        phi = -0.05f * static_cast<float>(std::min(min_en_manhattan, 24));
        enemy_in_zoning_range = (min_en_manhattan <= bombRadius + 3);
    }

    res.phi = phi;
    res.safeEscapeFromHere = safe_escape_here;
    res.bombTargetsHere = targets_here;
    res.enemyTargetsHere = enemy_targets_here;
    res.enemyInZoningRange = enemy_in_zoning_range;
    res.enemySpaceCompressedHere = compressed_here;
    res.trapBombHere = trap_bomb_here;
    res.totalEnemySafeTiles = total_enemy_safe_tiles;
    res.trappedEnemiesCount = trapped_enemies_count;
    res.inDanger = in_danger;
    res.escapeAction = escape_action;
    res.safeEscapeMoves = std::move(safe_escape_moves);
    res.safeTransitMoves = std::move(safe_transit_moves);
    res.safeReachableCount = safe_reachable_count;
    res.huntAction = hunt_action;
    res.validMoves = std::move(valid_moves);
    res.canPlaceBomb = can_place_bomb;
    res.canPushBombNow = can_push_bomb_now;
    res.pushActions = std::move(push_actions);
    res.tacticalPushActions = std::move(tactical_push_actions);
    res.activeBombsCount = active_bombs_count;
    res.localActiveBombs = local_active_bombs;
    if (!bombing_sites.empty()) {
        res.hasClosestBombingSite = true;
        res.closestBombingSite = bombing_sites[0];
    }
    return res;
}
