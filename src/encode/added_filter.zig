const std = @import("std");

pub const Token = struct {
    id: u32,
    content: []const u8,
};

pub const Event = struct {
    start: u32,
    end: u32,
    id: u32,
};

/// A reusable index over an immutable, matcher-ordered token table. The byte
/// map handles arbitrary initial-byte sets; one initial byte retains the
/// standard library's vectorized substring search. Initial-byte buckets keep
/// candidate matching proportional to literals that can actually match.
pub fn Matcher(comptime TokenType: type) type {
    return struct {
        const Self = @This();

        tokens: []const TokenType,
        is_start: [256]bool,
        bucket_heads: [256]u32,
        next_token: []u32,
        first_start: u8,
        start_count: u16,

        pub fn init(allocator: std.mem.Allocator, tokens: []const TokenType) !Self {
            var self = Self{
                .tokens = tokens,
                .is_start = @splat(false),
                .bucket_heads = @splat(std.math.maxInt(u32)),
                .next_token = &.{},
                .first_start = 0,
                .start_count = 0,
            };
            for (tokens, 0..) |token, token_index| {
                std.debug.assert(token.content.len > 0);
                if (token_index > 0) {
                    std.debug.assert(
                        tokens[token_index - 1].content.len >= token.content.len,
                    );
                }
                const first = token.content[0];
                if (!self.is_start[first]) {
                    if (self.start_count == 0) self.first_start = first;
                    self.is_start[first] = true;
                    self.start_count += 1;
                }
            }
            if (self.start_count > 1) {
                self.next_token = try allocator.alloc(u32, tokens.len);
                var token_index = tokens.len;
                while (token_index > 0) {
                    token_index -= 1;
                    const first = tokens[token_index].content[0];
                    self.next_token[token_index] = self.bucket_heads[first];
                    self.bucket_heads[first] = @intCast(token_index);
                }
            }
            return self;
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            if (self.next_token.len > 0) allocator.free(self.next_token);
            self.* = undefined;
        }

        /// Apply the original longest-first policy only at possible literal starts.
        pub fn scan(
            self: *const Self,
            allocator: std.mem.Allocator,
            text: []const u8,
            out: *std.ArrayList(Event),
        ) !void {
            if (text.len > std.math.maxInt(u32)) return error.Unsupported;
            var search_start: usize = 0;
            while (self.nextMatch(text, search_start)) |event| {
                try out.append(allocator, event);
                search_start = event.end;
            }
        }

        /// Find the next complete match without allocating. A null result proves
        /// that no literal occurs at or after `start`.
        pub fn nextMatch(
            self: *const Self,
            text: []const u8,
            start: usize,
        ) ?Event {
            std.debug.assert(text.len <= std.math.maxInt(u32));
            std.debug.assert(start <= text.len);
            var search_start = start;
            while (search_start < text.len) {
                const match_start = self.findCandidate(text, search_start) orelse break;
                if (self.matchCandidate(text, match_start)) |event| return event;
                search_start = match_start + 1;
            }
            return null;
        }

        fn matchCandidate(self: *const Self, text: []const u8, index: usize) ?Event {
            std.debug.assert(index < text.len);
            if (self.start_count == 1) {
                return matchAt(TokenType, self.tokens, text, index);
            }
            var token_index = self.bucket_heads[text[index]];
            while (token_index != std.math.maxInt(u32)) {
                const token = self.tokens[token_index];
                std.debug.assert(token.content[0] == text[index]);
                const content = token.content;
                if (content.len <= text.len - index) {
                    if (std.mem.eql(u8, content, text[index..][0..content.len])) {
                        return .{
                            .start = @intCast(index),
                            .end = @intCast(index + content.len),
                            .id = token.id,
                        };
                    }
                }
                token_index = self.next_token[token_index];
            }
            return null;
        }

        fn findCandidate(self: *const Self, text: []const u8, start: usize) ?usize {
            std.debug.assert(start < text.len);
            if (self.start_count == 0) return null;
            if (self.start_count == 1) {
                return std.mem.findScalarPos(u8, text, start, self.first_start);
            }
            for (text[start..], start..) |byte, index| {
                if (self.is_start[byte]) return index;
            }
            return null;
        }
    };
}

fn matchAt(
    comptime TokenType: type,
    tokens: []const TokenType,
    text: []const u8,
    index: usize,
) ?Event {
    std.debug.assert(index < text.len);
    for (tokens) |token| {
        const content = token.content;
        if (content.len > text.len - index) continue;
        if (std.mem.eql(u8, content, text[index..][0..content.len])) {
            return .{
                .start = @intCast(index),
                .end = @intCast(index + content.len),
                .id = token.id,
            };
        }
    }
    return null;
}
