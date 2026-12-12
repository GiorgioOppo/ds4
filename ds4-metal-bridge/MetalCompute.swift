import Foundation
import Metal

/// Fixed compute kernels for DwarfStar's OpenGL projection tiles. No guest
/// code is compiled. All input and output buffers use little-endian layout.
final class MetalCompute {
    private struct Failure: LocalizedError, CustomStringConvertible {
        let description: String
        var errorDescription: String? { description }
        init(_ message: String) { description = message }
    }

    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let q8: MTLComputePipelineState
    private let bf16: MTLComputePipelineState
    private let bf16Pair: MTLComputePipelineState
    private var inputBuffer, outputBuffer: MTLBuffer?

    var name: String { device.name }
    // The host serializes dispatches. This is GPU time reported by Metal,
    // excluding the transfer from Linux and the CPU work in DwarfStar.
    private(set) var gpuSeconds: Double = 0

    init() throws {
        guard let gpu = MTLCreateSystemDefaultDevice(), let queue = gpu.makeCommandQueue() else {
            throw Failure("Metal device or command queue unavailable")
        }
        let options = MTLCompileOptions()
        // Reassociation would discard the error terms of the compensated sum.
        options.mathMode = .safe
        let library = try gpu.makeLibrary(source: Self.kernels, options: options)
        func pipeline(_ entry: String) throws -> MTLComputePipelineState {
            guard let function = library.makeFunction(name: entry) else {
                throw Failure("Metal function missing: \(entry)")
            }
            let result = try gpu.makeComputePipelineState(function: function)
            guard result.maxTotalThreadsPerThreadgroup >= 64 else {
                throw Failure("Metal kernel \(entry) needs 64 threads per group")
            }
            return result
        }
        self.device = gpu
        self.queue = queue
        q8 = try pipeline("project_q8")
        bf16 = try pipeline("project_bf16")
        bf16Pair = try pipeline("project_bf16_pair")
        guard bf16.threadExecutionWidth.nonzeroBitCount == 1,
              bf16.threadExecutionWidth == bf16Pair.threadExecutionWidth else {
            throw Failure("BF16 kernels need matching power-of-two SIMD widths")
        }
    }

    static func validGrid(kind: UInt32, rows: UInt32, tokens: UInt32) -> Bool {
        guard (1...65535).contains(rows), tokens > 0 else { return false }
        return (kind == 1 && tokens <= 16) || (kind == 2 && tokens <= 64)
    }

    private func upload(_ data: Data) throws -> MTLBuffer {
        try data.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress,
                  let result = device.makeBuffer(bytes: base, length: bytes.count, options: .storageModeShared)
            else { throw Failure("Cannot upload Metal input buffer") }
            return result
        }
    }

    // Calls are serialized and the reply copies the valid output prefix
    // before either buffer can be reused. Neither belongs to the weight cache.
    private static func scratch(_ device: MTLDevice, _ buffer: inout MTLBuffer?, _ size: Int) throws -> MTLBuffer {
        if let b = buffer, b.length >= size { return b }
        guard let b = device.makeBuffer(length: size, options: .storageModeShared) else {
            throw Failure("Cannot allocate Metal projection buffer")
        }
        buffer = b
        return b
    }

    // Immutable tiles stay in a shared Metal buffer for the life of one
    // connection. Cache hits need neither a vsock transfer nor a second copy.
    struct WeightTile {
        fileprivate let buffer: MTLBuffer
        fileprivate let count: Int
    }

    func prepareWeights(_ data: Data) throws -> WeightTile {
        guard !data.isEmpty, data.count <= 64 << 20 else { throw Failure("Invalid weight buffer size") }
        return WeightTile(buffer: try upload(data), count: data.count)
    }

    func project(kind: UInt32, rows: UInt32, tokens: UInt32, params: [UInt32],
                 weights: WeightTile, inputs: Data, scales: Data) throws -> Data {
        // These are the dispatch caps in ds4_opengl.c. Bound factors before
        // multiplication, including the products used as uint indices on GPU.
        let limit = 64 << 20
        guard params.count == 4, Self.validGrid(kind: kind, rows: rows, tokens: tokens),
              weights.count <= limit, inputs.count <= limit, scales.count <= limit
        else { throw Failure("Invalid projection tile dimensions") }
        let nr = Int(rows), nt = Int(tokens)
        let n = Int(params[0])
        guard n > 0 else { throw Failure("Empty projection width") }
        let pipeline: MTLComputePipelineState
        let weightBytes: Int
        let pair = kind == 2 && n % 4 == 0 && nr >= 2 && nt >= 4
        switch kind {
        case 1:
            let groups = Int(params[1]), rank = Int(params[2]), start = Int(params[3])
            guard groups > 0, rank > 0, rank <= Int(UInt32.max) / groups,
                  start + nr <= groups * rank, nt * groups <= limit / 32 / n,
                  inputs.count == nt * groups * n * 32, scales.count == nt * groups * n * 4
            else { throw Failure("Invalid Q8_0 projection shape") }
            weightBytes = nr * n * 34
            pipeline = q8
        case 2:
            guard params[1] == 0, params[2] == 0, params[3] == 0,
                  inputs.count == nt * n * 4, scales.isEmpty
            else { throw Failure("Invalid BF16 projection shape") }
            weightBytes = nr * n * 2
            pipeline = pair ? bf16Pair : bf16
        default:
            throw Failure("Unknown Metal projection")
        }
        // OpenGL may pad only the last half-word of the entire tile. Metal
        // fetches the original packed half-words and never reads the padding.
        guard weights.count == weightBytes || weights.count == (weightBytes + 3) & ~3 else {
            throw Failure("Invalid projection weight length")
        }
        let outputBytes = nr * nt * 4
        return try autoreleasepool {
            let w = weights.buffer
            let x = try Self.scratch(device, &inputBuffer, inputs.count)
            inputs.copyBytes(to: x.contents().assumingMemoryBound(to: UInt8.self), count: inputs.count)
            let s = scales.isEmpty ? nil : try upload(scales)
            let y = try Self.scratch(device, &outputBuffer, outputBytes)
            guard let commands = queue.makeCommandBuffer(),
                  let encoder = commands.makeComputeCommandEncoder()
            else { throw Failure("Cannot allocate Metal projection resources") }
            var args = SIMD4<UInt32>(params[0], params[1], params[2], params[3])
            if kind == 2 { args.y = rows; args.z = tokens }
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(w, offset: 0, index: 0)
            encoder.setBuffer(x, offset: 0, index: 1)
            if let s { encoder.setBuffer(s, offset: 0, index: 2) }
            encoder.setBuffer(y, offset: 0, index: 3)
            encoder.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 4)
            let lanes = kind == 1 ? 64 : pipeline.threadExecutionWidth
            let tile = pair ? 2 : 1
            encoder.dispatchThreadgroups(MTLSize(width: (nr+tile-1)/tile, height: (nt+tile-1)/tile, depth: 1),
                                         threadsPerThreadgroup: MTLSize(width: lanes, height: 1, depth: 1))
            encoder.endEncoding()
            commands.commit()
            commands.waitUntilCompleted()
            guard commands.status == .completed else {
                throw Failure(commands.error?.localizedDescription ?? "Metal projection failed")
            }
            gpuSeconds += max(0, commands.gpuEndTime - commands.gpuStartTime)
            return Data(bytes: y.contents(), count: outputBytes)
        }
    }

    private static let kernels = """
    #include <metal_stdlib>
    using namespace metal;

    struct Q8Block {
        half scale;
        char values[32];
    };
    static_assert(sizeof(Q8Block) == 34, "Q8_0 block layout mismatch");

    kernel void project_q8(device const Q8Block *w [[buffer(0)]],
                           device const char *x [[buffer(1)]],
                           device const float *scales [[buffer(2)]],
                           device float *y [[buffer(3)]],
                           constant uint4 &args [[buffer(4)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint3 grid [[threadgroups_per_grid]],
                           uint lane [[thread_index_in_threadgroup]]) {
        const uint blocks = args.x;
        const uint xb = (group.y * args.y + (args.w + group.x) / args.z) * blocks;
        threadgroup float partial[64];
        float sum = 0.0f;
        for (uint base = 0; base < blocks; base += 64) {
            uint b = base + lane;
            if (b < blocks) {
                device const Q8Block &block = w[group.x * blocks + b];
                int dot8 = 0;
                for (uint j = 0; j < 32; ++j)
                    dot8 += int(block.values[j]) * int(x[(xb + b) * 32 + j]);
                partial[lane] = (float(block.scale) * scales[xb + b]) * float(dot8);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0)
                for (uint i = 0; i < min(64u, blocks - base); ++i) sum += partial[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0) y[group.y * grid.x + group.x] = sum;
    }

    // M1 Metal has no FP64. Approximate the GLSL double accumulator with
    // Neumaier compensation and the FMA product residual. Rounding and the
    // exponent range still differ from double, so compare with a tolerance.
    inline void add_term(thread float2 &acc, float v) {
        float s = acc.x + v;
        acc.y += fabs(acc.x) >= fabs(v) ? (acc.x - s) + v : (v - s) + acc.x;
        acc.x = s;
    }

    // A SIMD group computes either a single dot product or a 2x2
    // output tile. The same compensated reduction runs in both cases.
    inline float reduce_bf16(float2 sum, uint lanes) {
        for (uint step = lanes >> 1; step; step >>= 1) {
            float2 other = simd_shuffle_down(sum, ushort(step));
            add_term(sum, other.x);
            sum.y += other.y;
        }
        return sum.x + sum.y;
    }

    template <uint N>
    kernel void bf16_tile(device const ushort *w [[buffer(0)]],
                          device const float *x [[buffer(1)]],
                          device float *y [[buffer(3)]],
                          constant uint4 &args [[buffer(4)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint lanes [[threads_per_simdgroup]]) {
        const uint width = args.x, rows = args.y, tokens = args.z;
        const uint row = group.x * N, token = group.y * N;
        if (N == 1 && (width & 3u) != 0u) {
            float2 sum = 0.0f;
            for (uint i = lane; i < width; i += lanes) {
                float a = as_type<float>(uint(w[row * width + i]) << 16);
                float b = x[token * width + i], p = a * b;
                add_term(sum, p);
                sum.y += fma(a, b, -p);
            }
            float result = reduce_bf16(sum, lanes);
            if (lane == 0) y[token * rows + row] = result;
            return;
        }

        // Aligned Qwen rows. Reuse each weight across two tokens and
        // each activation across two rows. Clamp loads on the last tile
        // so all lanes follow the same reduction, then skip extra stores.
        device const ushort4 *wv = reinterpret_cast<device const ushort4 *>(w);
        device const float4 *xv = reinterpret_cast<device const float4 *>(x);
        const uint stride = width / 4u;
        float4 hi[N][N] = {}, lo[N][N] = {};
        for (uint i = lane; i < stride; i += lanes) {
            float4 b[N];
            #pragma unroll
            for (uint j = 0; j < N; ++j)
                b[j] = xv[min(token + j, tokens - 1u) * stride + i];
            #pragma unroll
            for (uint k = 0; k < N; ++k) {
                float4 a = as_type<float4>(uint4(wv[min(row + k, rows - 1u) * stride + i]) << 16);
                #pragma unroll
                for (uint j = 0; j < N; ++j) {
                    float4 h = hi[k][j], p = a * b[j], s = h + p;
                    lo[k][j] += select((p - s) + h, (h - s) + p, fabs(h) >= fabs(p));
                    lo[k][j] += fma(a, b[j], -p);
                    hi[k][j] = s;
                }
            }
        }
        #pragma unroll
        for (uint k = 0; k < N; ++k) {
            #pragma unroll
            for (uint j = 0; j < N; ++j) {
                float2 sum = 0.0f;
                for (uint i = 0; i < 4; ++i) {
                    add_term(sum, hi[k][j][i]);
                    sum.y += lo[k][j][i];
                }
                float result = reduce_bf16(sum, lanes);
                if (lane == 0 && row + k < rows && token + j < tokens)
                    y[(token+j) * rows + row+k] = result;
            }
        }
    }

    template [[host_name("project_bf16")]] kernel void bf16_tile<1>(
        device const ushort *, device const float *, device float *, constant uint4 &, uint3, uint, uint);
    template [[host_name("project_bf16_pair")]] kernel void bf16_tile<2>(
        device const ushort *, device const float *, device float *, constant uint4 &, uint3, uint, uint);
    """
}
