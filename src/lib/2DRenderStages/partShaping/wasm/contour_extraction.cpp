#include <cstdint>
#include <unordered_map>
#include <vector>

extern "C" {

struct Point {
    int32_t x;
    int32_t y;
};

struct Edge {
    uint32_t start;
    uint32_t end;
};

static uint32_t point_id(int32_t x, int32_t y, int32_t width) {
    return static_cast<uint32_t>(y * (width + 1) + x);
}

static Point point_from_id(uint32_t id, int32_t width, int32_t offset_x, int32_t offset_y) {
    const int32_t grid_width = width + 1;
    return Point{
        static_cast<int32_t>(id % grid_width) + offset_x,
        static_cast<int32_t>(id / grid_width) + offset_y,
    };
}

static uint64_t edge_key(uint32_t start, uint32_t end) {
    return (static_cast<uint64_t>(start) << 32) | static_cast<uint64_t>(end);
}

int32_t extract_loops_from_mask(
    const uint8_t* occupied,
    int32_t width,
    int32_t height,
    int32_t offset_x,
    int32_t offset_y,
    uint32_t* loop_offsets,
    uint32_t max_loops,
    int32_t* points_xy,
    uint32_t max_points,
    uint32_t* counts
) {
    if (
        occupied == nullptr ||
        loop_offsets == nullptr ||
        points_xy == nullptr ||
        counts == nullptr ||
        width <= 0 ||
        height <= 0
    ) {
        return 0;
    }

    std::vector<Edge> edges;
    edges.reserve(static_cast<size_t>(width) * static_cast<size_t>(height));
    std::unordered_map<uint32_t, std::vector<uint32_t>> adjacency;

    auto index_of = [width](int32_t x, int32_t y) {
        return y * width + x;
    };

    auto add_edge = [&](int32_t sx, int32_t sy, int32_t ex, int32_t ey) {
        const uint32_t start = point_id(sx, sy, width);
        const uint32_t end = point_id(ex, ey, width);
        edges.push_back(Edge{start, end});
        adjacency[start].push_back(end);
    };

    for (int32_t y = 0; y < height; y += 1) {
        for (int32_t x = 0; x < width; x += 1) {
            if (occupied[index_of(x, y)] == 0) {
                continue;
            }

            const bool left_empty = x == 0 || occupied[index_of(x - 1, y)] == 0;
            const bool right_empty = x == width - 1 || occupied[index_of(x + 1, y)] == 0;
            const bool top_empty = y == 0 || occupied[index_of(x, y - 1)] == 0;
            const bool bottom_empty = y == height - 1 || occupied[index_of(x, y + 1)] == 0;

            if (top_empty) {
                add_edge(x, y, x + 1, y);
            }
            if (right_empty) {
                add_edge(x + 1, y, x + 1, y + 1);
            }
            if (bottom_empty) {
                add_edge(x + 1, y + 1, x, y + 1);
            }
            if (left_empty) {
                add_edge(x, y + 1, x, y);
            }
        }
    }

    std::unordered_map<uint64_t, uint8_t> visited;
    visited.reserve(edges.size());

    uint32_t loop_count = 0;
    uint32_t point_count = 0;
    bool overflow = false;

    for (const Edge& edge : edges) {
        const uint64_t initial_key = edge_key(edge.start, edge.end);
        if (visited.find(initial_key) != visited.end()) {
            continue;
        }

        std::vector<uint32_t> loop;
        loop.reserve(64);
        loop.push_back(edge.start);

        uint32_t current = edge.start;
        uint32_t next = edge.end;
        uint32_t guard = 0;
        const uint32_t guard_limit = static_cast<uint32_t>(edges.size() * 2);
        bool closed = false;

        while (guard < guard_limit) {
            guard += 1;
            visited[edge_key(current, next)] = 1;
            current = next;

            if (current == edge.start) {
                closed = true;
                break;
            }

            loop.push_back(current);
            auto iter = adjacency.find(current);
            if (iter == adjacency.end()) {
                break;
            }

            bool found = false;
            for (uint32_t candidate : iter->second) {
                if (visited.find(edge_key(current, candidate)) == visited.end()) {
                    next = candidate;
                    found = true;
                    break;
                }
            }
            if (!found) {
                break;
            }
        }

        if (!closed || loop.size() < 3) {
            continue;
        }

        if (loop_count >= max_loops || point_count + loop.size() > max_points) {
            overflow = true;
            break;
        }

        loop_offsets[loop_count] = point_count;
        loop_count += 1;

        for (uint32_t point_id_value : loop) {
            const Point point = point_from_id(point_id_value, width, offset_x, offset_y);
            const uint32_t output_offset = point_count * 2;
            points_xy[output_offset] = point.x;
            points_xy[output_offset + 1] = point.y;
            point_count += 1;
        }
    }

    counts[0] = loop_count;
    counts[1] = point_count;
    counts[2] = overflow ? 1 : 0;
    return 1;
}

}
