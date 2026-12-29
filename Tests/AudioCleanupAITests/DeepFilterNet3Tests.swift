//
//  DeepFilterNet3Tests.swift
//  AudioCleanupAITests
//
//  Created by David Sherlock on 2026.
//

import Foundation
import Testing
@testable import AudioCleanupAI

private func loadFloats(_ name: String) throws -> [Float] {
    let url = try #require(Bundle.module.url(forResource: name, withExtension: "bin"))
    return try Data(contentsOf: url).withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
}

private func rms(_ x: ArraySlice<Float>) -> Float {
    x.isEmpty ? 0 : (x.reduce(0) { $0 + $1 * $1 } / Float(x.count)).squareRoot()
}

@Suite("DeepFilterNet3", .serialized)
struct DeepFilterNet3Tests {

    /// Two seconds of real speech in room noise, against what the original
    /// DeepFilterNet 0.5.6 (PyTorch and `libdf`) makes of them. The fixture must
    /// come from that program and never from a copy of this recipe: an earlier
    /// one did, and agreed with two mistakes for months.
    @Test("Matches the original program's output")
    func matchesGolden() throws {
        let input = try loadFloats("fixture_in")
        let expected = try loadFloats("fixture_out")
        let engine = try DeepFilterNet3()
        let output = try engine.enhance(input)

        let n = min(output.count, expected.count)
        #expect(n > 40_000)
        var noise: Float = 0, signal: Float = 0
        for i in 0..<n {
            let d = output[i] - expected[i]
            noise += d * d
            signal += expected[i] * expected[i]
        }
        let snr = 10 * log10(signal / max(noise, 1e-12))
        #expect(snr > 25, "SNR against the original = \(snr) dB (low = a DSP or layout bug)")
    }

    /// Independent of the golden: the pass should reduce broadband energy on a
    /// noisy input while preserving length.
    @Test("Denoises and preserves length")
    func denoises() throws {
        let input = try loadFloats("fixture_in")
        let engine = try DeepFilterNet3()
        let output = try engine.enhance(input)
        #expect(output.count == input.count)
        #expect(rms(output[...]) < rms(input[...]))
    }

    /// The public reducer at 48 kHz is a straight pass through the engine.
    @Test("Reducer preserves channel length at 48 kHz")
    func reducerRoundTrip() throws {
        let input = try loadFloats("fixture_in")
        var channels = [input]
        try DeepFilterNetReducer().reduce(&channels, sampleRate: 48_000, progress: nil)
        #expect(channels.count == 1)
        #expect(channels[0].count == input.count)
    }

    /// A limit leaves that share of the original in, and no limit leaves none.
    @Test("The attenuation limit mixes the original back in")
    func attenuationLimit() throws {
        let input = try loadFloats("fixture_in")
        var (all, some, none) = ([input], [input], [input])
        try DeepFilterNetReducer().reduce(&all, sampleRate: 48_000, progress: nil)
        try DeepFilterNetReducer(attenuationLimit: 20).reduce(&some, sampleRate: 48_000, progress: nil)
        try DeepFilterNetReducer(attenuationLimit: 0).reduce(&none, sampleRate: 48_000, progress: nil)
        #expect(zip(zip(input, all[0]), some[0]).allSatisfy { abs($0.0 * 0.1 + $0.1 * 0.9 - $1) < 1e-5 })
        #expect(none[0] == input)
    }
}
