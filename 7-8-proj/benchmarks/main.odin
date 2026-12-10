package benchmarks

import "core:fmt"
import "core:math/rand"
import "core:slice"
import "core:time"
import mlp "pinned:libmlp"

Sample_Count :: 11

Shape :: struct {
	m, k, n: int,
}

main :: proc() {
	rand.reset(420)
	shapes := [?]Shape{{128, 784, 128}, {128, 128, 64}, {128, 64, 32}, {128, 32, 10}}

    lhs := mlp.Matrix{make([]f32, m * k), m, k}
    rhs := mlp.Matrix{make([]f32, k * n), k, n}
    bias := make([]f32, n)
    dst := mlp.Matrix{make([]f32, m * n), m, n}
    defer delete(lhs.data)
    defer delete(rhs.data)
    defer delete(bias)
    defer delete(dst.data)

    m, k, n := shape.m, shape.k, shape.n

	for shape in shapes {

        inputs := [3][]f32{lhs.data, rhs.data, bias}
        for data in inputs {
            for &value in data {
                // Every variant receives the same f32 inputs.
                value = f32(rand.float32_range(-1, 1))
            }
        }

        for _ in 0 ..< 3 {
            mlp.matmul(lhs, rhs, bias, dst)
        }

        calls := max(4, 20_000_000 / (m * k * n))
        samples: [Sample_Count]f64
        for &sample in samples {
            start := time.tick_now()
            for _ in 0 ..< calls {
                mlp.matmul(lhs, rhs, bias, dst)
            }
            sample = time.duration_microseconds(time.tick_since(start)) / f64(calls)
        }
        slice.sort(samples[:])

        checksum: f64
        for value in dst.data {
            checksum += f64(value)
        }
        fmt.printfln("%d,%d,%d,%d,%d,%.3f,%.9f", size_of(f32) * 8, m, k, n, calls, samples[Sample_Count / 2], checksum)
	}
}
