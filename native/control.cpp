#include <algorithm>
#include <cmath>
#include <new>
#include <vector>

struct Packet {
    int arrival;
    int source;
};

struct DelayQueue {
    std::vector<Packet> pending;
    int active = -1;
};

extern "C" {
DelayQueue* create_queue() { return new (std::nothrow) DelayQueue; }
void destroy_queue(DelayQueue* queue) { delete queue; }

int deliver(DelayQueue* queue, int tick, int delay) noexcept {
    try {
        queue->pending.push_back({tick + delay, tick});
    } catch (const std::bad_alloc&) {
        return -2;
    }
    for (const Packet& packet : queue->pending) {
        if (packet.arrival <= tick)
            queue->active = std::max(queue->active, packet.source);
    }
    auto obsolete = [=](const Packet& p) {
        return p.arrival <= tick || p.source <= queue->active;
    };
    auto& pending = queue->pending;
    pending.erase(std::remove_if(pending.begin(), pending.end(), obsolete), pending.end());
    return queue->active;
}

void reference_window(const double* table, int rows, int columns, int frame,
                      double advance, double* out) {
    for (int i = 0; i < 10; ++i) {
        const double index = std::clamp(frame + 1.0 + i + advance, 0.0, rows - 1.0);
        const int lo = static_cast<int>(index);
        const int hi = std::min(lo + 1, rows - 1);
        const double w = index - lo;
        for (int j = 0; j < columns; ++j)
            out[i * columns + j] = (1.0 - w) * table[lo * columns + j] + w * table[hi * columns + j];
    }
}

void joint_pd(int count, const double* target, const double* position, const double* velocity,
              const double* kp, const double* kd, const double* effort,
              double* desired, double* command) {
    for (int j = 0; j < count; ++j) {
        desired[j] = kp[j] * (target[j] - position[j]) - kd[j] * velocity[j];
        command[j] = std::clamp(desired[j], -effort[j], effort[j]);
    }
}
}
