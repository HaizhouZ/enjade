#include <algorithm>
#include <cassert>
#include <iostream>
#include <random>
#include <vector>
using std::max;
using std::min;
#define __device__
#define __clz __builtin_clz
#include "../../src/vertex_lab/assembly/bsr/row_arena.cuh"
int main() {
  std::mt19937 random(71239);
  int checked = 0;
  for (int unit : {1, 8})
    for (int order = 1; order <= 12; order++) {
      int pool = unit * (1 << order);
      std::vector<signed char> tree(2 * pool / unit, -1);
      tree[1] = order;
      std::vector<int> used(pool, 0), base(32, -1), size(32, 0);
      for (int step = 0; step < 4000; step++) {
        int row = random() % 32;
        if (base[row] >= 0) {
          arena_release(tree.data(), pool, unit, base[row], size[row]);
          for (int j = base[row]; j < base[row] + size[row]; j++) {
            assert(used[j]);
            used[j] = 0;
          }
          base[row] = -1;
        } else {
          int length = 1 + random() % min(pool, 128 * unit),
              pos = arena_take(tree.data(), pool, unit, length);
          if (pos >= 0) {
            size[row] = unit << arena_order((length + unit - 1) / unit);
            base[row] = pos;
            assert(pos % size[row] == 0 && pos + size[row] <= pool);
            for (int j = pos; j < pos + size[row]; j++) {
              assert(!used[j]);
              used[j] = 1;
            }
          }
        }
        checked++;
      }
      for (int row = 0; row < 32; row++)
        if (base[row] >= 0)
          arena_release(tree.data(), pool, unit, base[row], size[row]);
      assert(tree[1] == order);
      assert(arena_take(tree.data(), pool, unit, pool) == 0);
      assert(arena_take(tree.data(), pool, unit, 1) == -1);
    }
  std::cout << checked << " randomized allocation/release checks passed\n";
}
