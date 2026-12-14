const std = @import("std");

pub const none = std.math.maxInt(u32);
pub const default_input_bytes_max: u32 = 4096;

pub const Mode = enum {
    off,
    audit,
    certified,
};

pub const MatcherLayout = enum {
    masked,
    compact,
};

pub const SearchSemantics = enum {
    deterministic,
    sampling,
    n_best,
    dropout,
    modified_scores,
};

/// Exact signed dyadic value: coefficient * 2^exponent. All binary64 weights
/// and error bounds are converted without rounding before comparison.
pub const Dyadic = struct {
    coefficient: i128,
    exponent: i32,
};

fn exponentOf(value: f64) !i32 {
    if (!std.math.isFinite(value)) return error.UnsupportedArithmetic;
    const bits: u64 = @bitCast(value);
    const exponent_bits: u11 = @truncate(bits >> 52);
    if (exponent_bits == 0) {
        if ((bits & 0x000f_ffff_ffff_ffff) == 0) return 0;
        return error.UnsupportedArithmetic;
    }
    return @as(i32, exponent_bits) - 1023 - 52;
}

pub fn dyadic(value: f64) !Dyadic {
    const exponent = try exponentOf(value);
    if (value == 0) return .{ .coefficient = 0, .exponent = exponent };
    const bits: u64 = @bitCast(value);
    const fraction = bits & 0x000f_ffff_ffff_ffff;
    const mantissa = (@as(u64, 1) << 52) | fraction;
    const signed: i128 = @intCast(mantissa);
    return .{
        .coefficient = if (value < 0) -signed else signed,
        .exponent = exponent,
    };
}

fn shiftMagnitude(magnitude: u128, shift: i32) !u128 {
    if (shift < 0 or shift >= 128) return error.UnsupportedArithmetic;
    const amount: u7 = @intCast(shift);
    if (magnitude > (@as(u128, std.math.maxInt(u128)) >> amount)) {
        return error.UnsupportedArithmetic;
    }
    return magnitude << amount;
}

fn alignedCoefficient(value: f64, exponent: i32) !i128 {
    const item = try dyadic(value);
    if (item.coefficient == 0) return 0;
    const shift = item.exponent - exponent;
    const negative = item.coefficient < 0;
    const magnitude: u128 = @intCast(if (negative) -item.coefficient else item.coefficient);
    const shifted = try shiftMagnitude(magnitude, shift);
    if (shifted > std.math.maxInt(i128)) return error.UnsupportedArithmetic;
    const signed: i128 = @intCast(shifted);
    return if (negative) -signed else signed;
}

fn normalized(value: Dyadic) Dyadic {
    if (value.coefficient == 0) return .{ .coefficient = 0, .exponent = 0 };
    var coefficient = value.coefficient;
    var exponent = value.exponent;
    var remaining: u8 = 127;
    while ((coefficient & 1) == 0 and remaining > 0) : (remaining -= 1) {
        coefficient >>= 1;
        exponent += 1;
    }
    return .{ .coefficient = coefficient, .exponent = exponent };
}

pub const ExactSum = struct {
    coefficient: i128 = 0,
    exponent: i32,

    pub fn init(weights: []const f64) !ExactSum {
        if (weights.len == 0) return error.UnsupportedArithmetic;
        var exponent = try exponentOf(weights[0]);
        for (weights[1..]) |weight| exponent = @min(exponent, try exponentOf(weight));
        return .{ .exponent = exponent };
    }

    pub fn add(self: *ExactSum, weight: f64, negative: bool) !void {
        var term = try alignedCoefficient(weight, self.exponent);
        if (negative) term = -term;
        const result = @addWithOverflow(self.coefficient, term);
        if (result[1] != 0) return error.UnsupportedArithmetic;
        self.coefficient = result[0];
    }

    pub fn value(self: ExactSum) Dyadic {
        return normalized(.{ .coefficient = self.coefficient, .exponent = self.exponent });
    }
};

pub fn subtract(left: Dyadic, right: Dyadic) !Dyadic {
    const exponent = @min(left.exponent, right.exponent);
    const left_shift = left.exponent - exponent;
    const right_shift = right.exponent - exponent;
    const left_magnitude: u128 = @intCast(if (left.coefficient < 0)
        -left.coefficient
    else
        left.coefficient);
    const right_magnitude: u128 = @intCast(if (right.coefficient < 0)
        -right.coefficient
    else
        right.coefficient);
    const left_shifted = try shiftMagnitude(left_magnitude, left_shift);
    const right_shifted = try shiftMagnitude(right_magnitude, right_shift);
    if (left_shifted > std.math.maxInt(i128)) return error.UnsupportedArithmetic;
    if (right_shifted > std.math.maxInt(i128)) return error.UnsupportedArithmetic;
    const left_signed: i128 = @intCast(left_shifted);
    const right_signed: i128 = @intCast(right_shifted);
    const left_aligned = if (left.coefficient < 0) -left_signed else left_signed;
    const right_aligned = if (right.coefficient < 0) -right_signed else right_signed;
    const result = @subWithOverflow(left_aligned, right_aligned);
    if (result[1] != 0) return error.UnsupportedArithmetic;
    return normalized(.{ .coefficient = result[0], .exponent = exponent });
}

pub fn approximate(value: Dyadic) f128 {
    return @as(f128, @floatFromInt(value.coefficient)) *
        std.math.pow(f128, 2, @floatFromInt(value.exponent));
}

fn nextUp(value: f64) f64 {
    std.debug.assert(value >= 0);
    std.debug.assert(std.math.isFinite(value));
    if (value == 0) return @bitCast(@as(u64, 1));
    const bits: u64 = @bitCast(value);
    return @bitCast(bits + 1);
}

fn outwardAdd(left: f64, right: f64) !f64 {
    if (left < 0 or right < 0) return error.UnsupportedArithmetic;
    const sum = left + right;
    if (!std.math.isFinite(sum)) return error.UnsupportedArithmetic;
    return nextUp(sum);
}

fn spacingBound(bound: f64) !f64 {
    if (!std.math.isFinite(bound)) return error.UnsupportedArithmetic;
    if (bound < std.math.floatMin(f64)) return error.UnsupportedArithmetic;
    return nextUp(bound) - bound;
}

pub const Domain = struct {
    input_bytes_max: u32,
    steps_max: u32,
    min_weight_bits: u64,
    max_weight_bits: u64,
    unknown_weight_bits: u64,
    score_bound: f64,

    pub fn init(
        scores: []const f64,
        unknown_weight: f64,
        input_bytes_max: u32,
    ) !Domain {
        if (scores.len == 0) return error.InvalidVocab;
        if (input_bytes_max == 0) return error.InvalidDomain;
        var min_weight = unknown_weight;
        var max_weight = unknown_weight;
        var magnitude_max: f64 = 0;
        for (scores) |weight| {
            _ = try dyadic(weight);
            min_weight = @min(min_weight, weight);
            max_weight = @max(max_weight, weight);
            magnitude_max = @max(magnitude_max, @abs(weight));
        }
        _ = try dyadic(unknown_weight);
        magnitude_max = @max(magnitude_max, @abs(unknown_weight));
        const steps_max = input_bytes_max;
        var score_bound: f64 = 0;
        if (magnitude_max != 0) {
            for (0..steps_max) |_| {
                const sum_bound = try outwardAdd(score_bound, magnitude_max);
                const error_bound = try spacingBound(sum_bound);
                score_bound = try outwardAdd(sum_bound, error_bound);
            }
        }
        return .{
            .input_bytes_max = input_bytes_max,
            .steps_max = steps_max,
            .min_weight_bits = @bitCast(min_weight),
            .max_weight_bits = @bitCast(max_weight),
            .unknown_weight_bits = @bitCast(unknown_weight),
            .score_bound = score_bound,
        };
    }
};

pub const ProofStep = struct {
    input_bound: f64,
    sum_bound: f64,
    error_bound: f64,
};

pub const Proof = struct {
    direct_step: ProofStep,
    steps: []ProofStep,
    error_sum: Dyadic,
    margin_after_error: Dyadic,
    proven: bool,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Proof) void {
        self.allocator.free(self.steps);
        self.* = undefined;
    }
};

/// Certifies strict improvement over the whole symmetric incoming-score
/// enclosure. Every interval endpoint addition is rounded outward once more
/// than the hardware operation, and each error is the largest adjacent binary64
/// spacing over the corresponding enclosure.
pub fn prove(
    allocator: std.mem.Allocator,
    domain: Domain,
    direct_weight: f64,
    witness_weights: []const f64,
    mathematical_margin: Dyadic,
) !Proof {
    if (witness_weights.len < 2) return error.InvalidWitness;
    const direct_sum_bound = try outwardAdd(domain.score_bound, @abs(direct_weight));
    const direct_step: ProofStep = .{
        .input_bound = domain.score_bound,
        .sum_bound = direct_sum_bound,
        .error_bound = try spacingBound(direct_sum_bound),
    };
    const steps = try allocator.alloc(ProofStep, witness_weights.len);
    errdefer allocator.free(steps);
    var error_weights = try allocator.alloc(f64, witness_weights.len + 1);
    defer allocator.free(error_weights);
    error_weights[0] = direct_step.error_bound;
    var input_bound = domain.score_bound;
    for (witness_weights, 0..) |weight, index| {
        const sum_bound = try outwardAdd(input_bound, @abs(weight));
        const error_bound = try spacingBound(sum_bound);
        steps[index] = .{
            .input_bound = input_bound,
            .sum_bound = sum_bound,
            .error_bound = error_bound,
        };
        error_weights[index + 1] = error_bound;
        input_bound = try outwardAdd(sum_bound, error_bound);
    }
    var error_sum = try ExactSum.init(error_weights);
    for (error_weights) |weight| try error_sum.add(weight, false);
    const margin_after = try subtract(mathematical_margin, error_sum.value());
    return .{
        .direct_step = direct_step,
        .steps = steps,
        .error_sum = error_sum.value(),
        .margin_after_error = margin_after,
        .proven = margin_after.coefficient > 0,
        .allocator = allocator,
    };
}

/// Replays the known witness in reference precision at the actual incoming
/// score. Only a strict floating-point win permits runtime suppression.
pub fn runtimeWitnessWins(
    incoming_score: f64,
    direct_weight: f64,
    witness_weights: []const f64,
) bool {
    @setFloatMode(.strict);
    if (witness_weights.len < 2) return false;
    const direct = incoming_score + direct_weight;
    var witness = incoming_score;
    for (witness_weights) |weight| witness = witness + weight;
    return witness > direct;
}

pub const WitnessSpan = struct {
    id: u32,
    begin: u32,
    end: u32,
};

pub const Candidate = struct {
    id: u32,
    unit_len: u32,
    direct_score_bits: u64,
    audit_score_bits: u64,
    witness_offset: u32,
    witness_count: u32,
    proof_offset: u32,
    proof_count: u32,
    mathematical_margin: Dyadic,
    margin_after_error: Dyadic,
    exact_arithmetic: bool,
    suppression_eligible: bool,
    static_proven: bool,
    corpus_frequency: u64 = 0,
};

pub const Audit = struct {
    candidates: []Candidate,
    witness_spans: []WitnessSpan,
    direct_steps: []ProofStep,
    proof_steps: []ProofStep,
    candidate_by_id: []u32,
    static_words: []u64,
    model_digest: [32]u8,
    domain: Domain,
    ordinary_count: u32,
    raw_count: u32,
    eligible_count: u32,
    proven_count: u32,
    unsupported_count: u32,
    recursive: bool,
    allocator: std.mem.Allocator,

    pub fn deinit(self: *Audit) void {
        self.allocator.free(self.static_words);
        self.allocator.free(self.candidate_by_id);
        self.allocator.free(self.proof_steps);
        self.allocator.free(self.direct_steps);
        self.allocator.free(self.witness_spans);
        self.allocator.free(self.candidates);
        self.* = undefined;
    }

    pub fn candidate(self: *const Audit, id: u32) ?*const Candidate {
        if (@as(usize, id) >= self.candidate_by_id.len) return null;
        const index = self.candidate_by_id[id];
        if (index == none) return null;
        return &self.candidates[index];
    }

    pub fn witness(self: *const Audit, candidate_value: *const Candidate) []const WitnessSpan {
        return self.witness_spans[candidate_value.witness_offset..][0..candidate_value.witness_count];
    }

    pub fn steps(self: *const Audit, candidate_value: *const Candidate) []const ProofStep {
        return self.proof_steps[candidate_value.proof_offset..][0..candidate_value.proof_count];
    }

    pub fn isStaticallySuppressed(self: *const Audit, id: u32) bool {
        const word = @as(usize, id) / 64;
        const bit: u6 = @intCast(id % 64);
        return (self.static_words[word] & (@as(u64, 1) << bit)) != 0;
    }

    pub fn staticBytes(self: *const Audit) usize {
        return self.candidates.len * @sizeOf(Candidate) +
            self.witness_spans.len * @sizeOf(WitnessSpan) +
            self.direct_steps.len * @sizeOf(ProofStep) +
            self.proof_steps.len * @sizeOf(ProofStep) +
            self.candidate_by_id.len * @sizeOf(u32) +
            self.static_words.len * @sizeOf(u64);
    }
};

test "E7 rounding counterexample keeps the direct long piece" {
    const incoming = -@as(f64, 1 << 54);
    const witness = [_]f64{ -0.5, -0.5 };
    var sum = try ExactSum.init(&.{ -0.5, -0.5, -2.0 });
    try sum.add(-0.5, false);
    try sum.add(-0.5, false);
    try sum.add(-2.0, true);
    const margin = sum.value();
    try std.testing.expectEqual(@as(i128, 1), margin.coefficient);
    try std.testing.expectEqual(@as(i32, 0), margin.exponent);
    try std.testing.expect(!runtimeWitnessWins(incoming, -2.0, &witness));
    try std.testing.expect(runtimeWitnessWins(0, -2.0, &witness));

    const domain: Domain = .{
        .input_bytes_max = 64,
        .steps_max = 64,
        .min_weight_bits = @bitCast(incoming),
        .max_weight_bits = @bitCast(@as(f64, 0)),
        .unknown_weight_bits = @bitCast(incoming),
        .score_bound = @abs(incoming),
    };
    var proof = try prove(std.testing.allocator, domain, -2.0, &witness, margin);
    defer proof.deinit();
    try std.testing.expect(!proof.proven);
}
