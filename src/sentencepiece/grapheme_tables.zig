const std = @import("std");

/// Unicode 18 grapheme categories, transcoded from unicode-segmentation 1.14.0's
/// generated tables. Each six-byte little-endian record packs a 21-bit start,
/// 21-bit inclusive-length delta, and four-bit category. Packing keeps the
/// source compact while the compile-time decode retains binary-search lookup.
pub const unicode_version: [3]u8 = .{ 18, 0, 0 };

pub const Category = enum(u4) {
    any,
    cr,
    control,
    extend,
    extended_pictographic,
    incb_consonant,
    l,
    lf,
    lv,
    lvt,
    prepend,
    regional_indicator,
    spacing_mark,
    t,
    v,
    zwj,
};

const Range = struct {
    start: u21,
    end: u21,
    category: Category,
};

const range_count: usize = 1626;
const packed_record_bytes: usize = 6;
const packed_ranges =
    "AAAgAQAICgAAAAAcCwAgAAAIDQAAAAAEDgAgAgAIfwAABAAIqQAAAAAQrQAAAAAIrgAAAAAQAAPgDQAMgwTAAAAMkQWABQAM" ++
    "vwUAAAAMwQUgAAAMxAUgAAAMxwVAAAAMAAagAAAoEAZAAQAMHAYAAAAISwaAAgAMcAYAAAAM1gbAAAAM3QYAAAAo3wagAAAM" ++
    "5wYgAAAM6gZgAAAMDwcAAAAoEQcAAAAMMAdAAwAMpgdAAQAM6wcAAQAM/QcAAAAMFghgAAAMGwgAAQAMJQhAAAAMKQiAAAAM" ++
    "WQhAAAAMkAggAAAolwgAAQAMygjgAgAM4ggAAAAo4wjgAwAMAwkAAAAwFQmABAAUOgkAAAAMOwkAAAAwPAkAAAAMPglAAAAw" ++
    "QQngAAAMSQlgAAAwTQkAAAAMTgkgAAAwUQnAAAAMWAngAAAUYgkgAAAMeAngAAAUgQkAAAAMggkgAAAwlQlgAgAUqgnAAAAU" ++
    "sgkAAAAUtglgAAAUvAkAAAAMvgkAAAAMvwkgAAAwwQlgAAAMxwkgAAAwywkgAAAwzQkAAAAM1wkAAAAM3AkgAAAU3wkAAAAU" ++
    "4gkgAAAM8AkgAAAU/gkAAAAMAQogAAAMAwoAAAAwPAoAAAAMPgpAAAAwQQogAAAMRwogAAAMSwpAAAAMUQoAAAAMcAogAAAM" ++
    "dQoAAAAMgQogAAAMgwoAAAAwlQpgAgAUqgrAAAAUsgogAAAUtQqAAAAUvAoAAAAMvgpAAAAwwQqAAAAMxwogAAAMyQoAAAAw" ++
    "ywogAAAwzQoAAAAM4gogAAAM+QoAAAAU+gqgAAAMAQsAAAAMAgsgAAAwFQtgAgAUKgvAAAAUMgsgAAAUNQuAAAAUPAsAAAAM" ++
    "PgsgAAAMQAsAAAAwQQtgAAAMRwsgAAAwSwsgAAAwTQsAAAAMUwuAAAAMXAsgAAAUXwsAAAAUYgsgAAAMcQsAAAAUggsAAAAM" ++
    "vgsAAAAMvwsAAAAwwAsAAAAMwQsgAAAwxgtAAAAwygtAAAAwzQsAAAAM1wsAAAAMAAwAAAAMAQxAAAAwBAwAAAAMFQxgAgAU" ++
    "KgzgAQAUPAwAAAAMPgxAAAAMQQxgAAAwRgxAAAAMSgxgAAAMVQwgAAAMWAxAAAAUYgwgAAAMgQwAAAAMggwgAAAwvAwAAAAM" ++
    "vgwAAAAwvwwgAAAMwQwAAAAwwgwAAAAMwwwgAAAwxgxAAAAMygxgAAAM1QwgAAAM4gwgAAAM8wwAAAAwAA0gAAAMAg0gAAAw" ++
    "FQ2gBAAUOw0gAAAMPg0AAAAMPw0gAAAwQQ1gAAAMRg1AAAAwSg1AAAAwTQ0AAAAMTg0AAAAoVw0AAAAMYg0gAAAMgQ0AAAAM" ++
    "gg0gAAAwyg0AAAAMzw0AAAAM0A0gAAAw0g1AAAAM1g0AAAAM2A3AAAAw3w0AAAAM8g0gAAAwMQ4AAAAMMw4AAAAwNA7AAAAM" ++
    "Rw7gAAAMsQ4AAAAMsw4AAAAwtA4AAQAMyA7AAAAMGA8gAAAMNQ8AAAAMNw8AAAAMOQ8AAAAMPg8gAAAwcQ+gAQAMfw8AAAAw" ++
    "gA+AAAAMhg8gAAAMjQ9AAQAMmQ9gBAAMxg8AAAAMABBABQAULRBgAAAMMRAAAAAwMhCgAAAMORAgAAAMOxAgAAAwPRAgAAAM" ++
    "PxAAAAAUUBCgAAAUVhAgAAAwWBAgAAAMWhBgAAAUXhBAAAAMYRAAAAAUZRAgAAAUbhBAAAAUcRBgAAAMdRCAAQAUghAAAAAM" ++
    "hBAAAAAwhRAgAAAMjRAAAAAMjhAAAAAUnRAAAAAMABHgCwAYYBHgCAA4qBHgCgA0XRNAAAAMEhdgAAAMMhdAAAAMUhcgAAAM" ++
    "chcgAAAMgBdgBgAUtBcgAAAMthcAAAAwtxfAAAAMvhfgAAAwxhcAAAAMxxcgAAAwyRdAAQAM3RcAAAAMCxhAAAAMDhgAAAAI" ++
    "DxgAAAAMhRggAAAMqRgAAAAMIBlAAAAMIxlgAAAwJxkgAAAMKRlAAAAwMBkgAAAwMhkAAAAMMxmgAAAwORlAAAAMFxogAAAM" ++
    "GRogAAAwGxoAAAAMIBqABgAUVRoAAAAwVhoAAAAMVxoAAAAwWBrAAAAMYBoAAAAMYhoAAAAMZRrgAAAMbRqgAAAwcxogAQAM" ++
    "fxoAAAAMsBoACAAMABtgAAAMBBsAAAAwCxsgAAAUExsABAAUNBsgAQAMPhtgAAAwQhtAAAAMRRvgAAAUaxsAAQAMgBsgAAAM" ++
    "ghsAAAAwgxugAwAUoRsAAAAwohtgAAAMphsgAAAwqBugAAAMrhsgAAAUuxtAAAAU5hsAAAAM5xsAAAAw6BsgAAAM6htAAAAw" ++
    "7RsAAAAM7hsAAAAw7xuAAAAMJBzgAAAwLBzgAAAMNBwgAAAwNhwgAAAM0BxAAAAM1ByAAQAM4RwAAAAw4hzAAAAM7RwAAAAM" ++
    "9BwAAAAM9xwAAAAw+BwgAAAMwB3gBwAMCyAAAAAIDCAAAAAMDSAAAAA8DiAgAAAIKCDAAAAIPCAAAAAQSSAAAAAQYCDgAQAI" ++
    "0CAABAAMIiEAAAAQOSEAAAAQlCGgAAAQqSEgAAAQGiMgAAAQKCMAAAAQzyMAAAAQ6SNAAQAQ+CNAAAAQwiQAAAAQqiUgAAAQ" ++
    "tiUAAAAQwCUAAAAQ+yVgAAAQACaAAAAQDiYAAAAQESYAAAAQFCYgAAAQGCYAAAAQHSYAAAAQICYAAAAQIiYgAAAQJiYAAAAQ" ++
    "KiYAAAAQLiYgAAAQOCZAAAAQQCYAAAAQQiYAAAAQSCZgAQAQXyYgAAAQYyYAAAAQZSYgAAAQaCYAAAAQeyYAAAAQfiYgAAAQ" ++
    "kiagAAAQmSYAAAAQmyYgAAAQoCYgAAAQpyYAAAAQqiYgAAAQsCYgAAAQvSYgAAAQxCYgAAAQyCYAAAAQziYgAAAQ0SYAAAAQ" ++
    "0yYgAAAQ6SYgAAAQ8CagAAAQ9yZgAAAQ/SYAAAAQAicAAAAQBScAAAAQCCegAAAQDycAAAAQEicAAAAQFCcAAAAQFicAAAAQ" ++
    "HScAAAAQIScAAAAQKCcAAAAQMycgAAAQRCcAAAAQRycAAAAQTCcAAAAQTicAAAAQUydAAAAQVycAAAAQYycgAAAQlSdAAAAQ" ++
    "oScAAAAQsCcAAAAQvycAAAAQNCkgAAAQBStAAAAQGysgAAAQUCsAAAAQVSsAAAAQ7yxAAAAMfy0AAAAM4C3gAwAMKjCgAAAM" ++
    "MDAAAAAQPTAAAAAQmTAgAAAMlzIAAAAQmTIAAAAQb6ZgAAAMdKYgAQAMnqYgAAAM8KYgAAAMAqgAAAAMBqgAAAAMC6gAAAAM" ++
    "I6ggAAAwJaggAAAMJ6gAAAAwLKgAAAAMgKggAAAwtKjgAQAwxKggAAAM4KggAgAM/6gAAAAMJqngAAAMR6lAAQAMUqkAAAAw" ++
    "U6kAAAAMYKmAAwAYgKlAAAAMg6kAAAAwialAAAAUj6lgBAAUs6kAAAAMtKkgAAAwtqlgAAAMuqkgAAAwvKkgAAAMvqkgAAAw" ++
    "wKkAAAAM4KmAAAAU5akAAAAM56kAAQAU+qmAAAAUKaqgAAAML6ogAAAwMaogAAAMM6ogAAAwNaogAAAMQ6oAAAAMTKoAAAAM" ++
    "TaoAAAAwYKrgAQAUcapAAAAUeqoAAAAUfKoAAAAMfqogAAAUsKoAAAAMsqpAAAAMt6ogAAAMvqogAAAMwaoAAAAM4KpAAQAU" ++
    "66oAAAAw7KogAAAM7qogAAAw9aoAAAAw9qoAAAAMwKtAAwAU46sgAAAw5asAAAAM5qsgAAAw6KsAAAAM6asgAAAw7KsAAAAw" ++
    "7asAAAAMAKwAAAAgAaxAAwAkHKwAAAAgHaxAAwAkOKwAAAAgOaxAAwAkVKwAAAAgVaxAAwAkcKwAAAAgcaxAAwAkjKwAAAAg" ++
    "jaxAAwAkqKwAAAAgqaxAAwAkxKwAAAAgxaxAAwAk4KwAAAAg4axAAwAk/KwAAAAg/axAAwAkGK0AAAAgGa1AAwAkNK0AAAAg" ++
    "Na1AAwAkUK0AAAAgUa1AAwAkbK0AAAAgba1AAwAkiK0AAAAgia1AAwAkpK0AAAAgpa1AAwAkwK0AAAAgwa1AAwAk3K0AAAAg" ++
    "3a1AAwAk+K0AAAAg+a1AAwAkFK4AAAAgFa5AAwAkMK4AAAAgMa5AAwAkTK4AAAAgTa5AAwAkaK4AAAAgaa5AAwAkhK4AAAAg" ++
    "ha5AAwAkoK4AAAAgoa5AAwAkvK4AAAAgva5AAwAk2K4AAAAg2a5AAwAk9K4AAAAg9a5AAwAkEK8AAAAgEa9AAwAkLK8AAAAg" ++
    "La9AAwAkSK8AAAAgSa9AAwAkZK8AAAAgZa9AAwAkgK8AAAAgga9AAwAknK8AAAAgna9AAwAkuK8AAAAgua9AAwAk1K8AAAAg" ++
    "1a9AAwAk8K8AAAAg8a9AAwAkDLAAAAAgDbBAAwAkKLAAAAAgKbBAAwAkRLAAAAAgRbBAAwAkYLAAAAAgYbBAAwAkfLAAAAAg" ++
    "fbBAAwAkmLAAAAAgmbBAAwAktLAAAAAgtbBAAwAk0LAAAAAg0bBAAwAk7LAAAAAg7bBAAwAkCLEAAAAgCbFAAwAkJLEAAAAg" ++
    "JbFAAwAkQLEAAAAgQbFAAwAkXLEAAAAgXbFAAwAkeLEAAAAgebFAAwAklLEAAAAglbFAAwAksLEAAAAgsbFAAwAkzLEAAAAg" ++
    "zbFAAwAk6LEAAAAg6bFAAwAkBLIAAAAgBbJAAwAkILIAAAAgIbJAAwAkPLIAAAAgPbJAAwAkWLIAAAAgWbJAAwAkdLIAAAAg" ++
    "dbJAAwAkkLIAAAAgkbJAAwAkrLIAAAAgrbJAAwAkyLIAAAAgybJAAwAk5LIAAAAg5bJAAwAkALMAAAAgAbNAAwAkHLMAAAAg" ++
    "HbNAAwAkOLMAAAAgObNAAwAkVLMAAAAgVbNAAwAkcLMAAAAgcbNAAwAkjLMAAAAgjbNAAwAkqLMAAAAgqbNAAwAkxLMAAAAg" ++
    "xbNAAwAk4LMAAAAg4bNAAwAk/LMAAAAg/bNAAwAkGLQAAAAgGbRAAwAkNLQAAAAgNbRAAwAkULQAAAAgUbRAAwAkbLQAAAAg" ++
    "bbRAAwAkiLQAAAAgibRAAwAkpLQAAAAgpbRAAwAkwLQAAAAgwbRAAwAk3LQAAAAg3bRAAwAk+LQAAAAg+bRAAwAkFLUAAAAg" ++
    "FbVAAwAkMLUAAAAgMbVAAwAkTLUAAAAgTbVAAwAkaLUAAAAgabVAAwAkhLUAAAAghbVAAwAkoLUAAAAgobVAAwAkvLUAAAAg" ++
    "vbVAAwAk2LUAAAAg2bVAAwAk9LUAAAAg9bVAAwAkELYAAAAgEbZAAwAkLLYAAAAgLbZAAwAkSLYAAAAgSbZAAwAkZLYAAAAg" ++
    "ZbZAAwAkgLYAAAAggbZAAwAknLYAAAAgnbZAAwAkuLYAAAAgubZAAwAk1LYAAAAg1bZAAwAk8LYAAAAg8bZAAwAkDLcAAAAg" ++
    "DbdAAwAkKLcAAAAgKbdAAwAkRLcAAAAgRbdAAwAkYLcAAAAgYbdAAwAkfLcAAAAgfbdAAwAkmLcAAAAgmbdAAwAktLcAAAAg" ++
    "tbdAAwAk0LcAAAAg0bdAAwAk7LcAAAAg7bdAAwAkCLgAAAAgCbhAAwAkJLgAAAAgJbhAAwAkQLgAAAAgQbhAAwAkXLgAAAAg" ++
    "XbhAAwAkeLgAAAAgebhAAwAklLgAAAAglbhAAwAksLgAAAAgsbhAAwAkzLgAAAAgzbhAAwAk6LgAAAAg6bhAAwAkBLkAAAAg" ++
    "BblAAwAkILkAAAAgIblAAwAkPLkAAAAgPblAAwAkWLkAAAAgWblAAwAkdLkAAAAgdblAAwAkkLkAAAAgkblAAwAkrLkAAAAg" ++
    "rblAAwAkyLkAAAAgyblAAwAk5LkAAAAg5blAAwAkALoAAAAgAbpAAwAkHLoAAAAgHbpAAwAkOLoAAAAgObpAAwAkVLoAAAAg" ++
    "VbpAAwAkcLoAAAAgcbpAAwAkjLoAAAAgjbpAAwAkqLoAAAAgqbpAAwAkxLoAAAAgxbpAAwAk4LoAAAAg4bpAAwAk/LoAAAAg" ++
    "/bpAAwAkGLsAAAAgGbtAAwAkNLsAAAAgNbtAAwAkULsAAAAgUbtAAwAkbLsAAAAgbbtAAwAkiLsAAAAgibtAAwAkpLsAAAAg" ++
    "pbtAAwAkwLsAAAAgwbtAAwAk3LsAAAAg3btAAwAk+LsAAAAg+btAAwAkFLwAAAAgFbxAAwAkMLwAAAAgMbxAAwAkTLwAAAAg" ++
    "TbxAAwAkaLwAAAAgabxAAwAkhLwAAAAghbxAAwAkoLwAAAAgobxAAwAkvLwAAAAgvbxAAwAk2LwAAAAg2bxAAwAk9LwAAAAg" ++
    "9bxAAwAkEL0AAAAgEb1AAwAkLL0AAAAgLb1AAwAkSL0AAAAgSb1AAwAkZL0AAAAgZb1AAwAkgL0AAAAggb1AAwAknL0AAAAg" ++
    "nb1AAwAkuL0AAAAgub1AAwAk1L0AAAAg1b1AAwAk8L0AAAAg8b1AAwAkDL4AAAAgDb5AAwAkKL4AAAAgKb5AAwAkRL4AAAAg" ++
    "Rb5AAwAkYL4AAAAgYb5AAwAkfL4AAAAgfb5AAwAkmL4AAAAgmb5AAwAktL4AAAAgtb5AAwAk0L4AAAAg0b5AAwAk7L4AAAAg" ++
    "7b5AAwAkCL8AAAAgCb9AAwAkJL8AAAAgJb9AAwAkQL8AAAAgQb9AAwAkXL8AAAAgXb9AAwAkeL8AAAAgeb9AAwAklL8AAAAg" ++
    "lb9AAwAksL8AAAAgsb9AAwAkzL8AAAAgzb9AAwAk6L8AAAAg6b9AAwAkBMAAAAAgBcBAAwAkIMAAAAAgIcBAAwAkPMAAAAAg" ++
    "PcBAAwAkWMAAAAAgWcBAAwAkdMAAAAAgdcBAAwAkkMAAAAAgkcBAAwAkrMAAAAAgrcBAAwAkyMAAAAAgycBAAwAk5MAAAAAg" ++
    "5cBAAwAkAMEAAAAgAcFAAwAkHMEAAAAgHcFAAwAkOMEAAAAgOcFAAwAkVMEAAAAgVcFAAwAkcMEAAAAgccFAAwAkjMEAAAAg" ++
    "jcFAAwAkqMEAAAAgqcFAAwAkxMEAAAAgxcFAAwAk4MEAAAAg4cFAAwAk/MEAAAAg/cFAAwAkGMIAAAAgGcJAAwAkNMIAAAAg" ++
    "NcJAAwAkUMIAAAAgUcJAAwAkbMIAAAAgbcJAAwAkiMIAAAAgicJAAwAkpMIAAAAgpcJAAwAkwMIAAAAgwcJAAwAk3MIAAAAg" ++
    "3cJAAwAk+MIAAAAg+cJAAwAkFMMAAAAgFcNAAwAkMMMAAAAgMcNAAwAkTMMAAAAgTcNAAwAkaMMAAAAgacNAAwAkhMMAAAAg" ++
    "hcNAAwAkoMMAAAAgocNAAwAkvMMAAAAgvcNAAwAk2MMAAAAg2cNAAwAk9MMAAAAg9cNAAwAkEMQAAAAgEcRAAwAkLMQAAAAg" ++
    "LcRAAwAkSMQAAAAgScRAAwAkZMQAAAAgZcRAAwAkgMQAAAAggcRAAwAknMQAAAAgncRAAwAkuMQAAAAgucRAAwAk1MQAAAAg" ++
    "1cRAAwAk8MQAAAAg8cRAAwAkDMUAAAAgDcVAAwAkKMUAAAAgKcVAAwAkRMUAAAAgRcVAAwAkYMUAAAAgYcVAAwAkfMUAAAAg" ++
    "fcVAAwAkmMUAAAAgmcVAAwAktMUAAAAgtcVAAwAk0MUAAAAg0cVAAwAk7MUAAAAg7cVAAwAkCMYAAAAgCcZAAwAkJMYAAAAg" ++
    "JcZAAwAkQMYAAAAgQcZAAwAkXMYAAAAgXcZAAwAkeMYAAAAgecZAAwAklMYAAAAglcZAAwAksMYAAAAgscZAAwAkzMYAAAAg" ++
    "zcZAAwAk6MYAAAAg6cZAAwAkBMcAAAAgBcdAAwAkIMcAAAAgIcdAAwAkPMcAAAAgPcdAAwAkWMcAAAAgWcdAAwAkdMcAAAAg" ++
    "dcdAAwAkkMcAAAAgkcdAAwAkrMcAAAAgrcdAAwAkyMcAAAAgycdAAwAk5McAAAAg5cdAAwAkAMgAAAAgAchAAwAkHMgAAAAg" ++
    "HchAAwAkOMgAAAAgOchAAwAkVMgAAAAgVchAAwAkcMgAAAAgcchAAwAkjMgAAAAgjchAAwAkqMgAAAAgqchAAwAkxMgAAAAg" ++
    "xchAAwAk4MgAAAAg4chAAwAk/MgAAAAg/chAAwAkGMkAAAAgGclAAwAkNMkAAAAgNclAAwAkUMkAAAAgUclAAwAkbMkAAAAg" ++
    "bclAAwAkiMkAAAAgiclAAwAkpMkAAAAgpclAAwAkwMkAAAAgwclAAwAk3MkAAAAg3clAAwAk+MkAAAAg+clAAwAkFMoAAAAg" ++
    "FcpAAwAkMMoAAAAgMcpAAwAkTMoAAAAgTcpAAwAkaMoAAAAgacpAAwAkhMoAAAAghcpAAwAkoMoAAAAgocpAAwAkvMoAAAAg" ++
    "vcpAAwAk2MoAAAAg2cpAAwAk9MoAAAAg9cpAAwAkEMsAAAAgEctAAwAkLMsAAAAgLctAAwAkSMsAAAAgSctAAwAkZMsAAAAg" ++
    "ZctAAwAkgMsAAAAggctAAwAknMsAAAAgnctAAwAkuMsAAAAguctAAwAk1MsAAAAg1ctAAwAk8MsAAAAg8ctAAwAkDMwAAAAg" ++
    "DcxAAwAkKMwAAAAgKcxAAwAkRMwAAAAgRcxAAwAkYMwAAAAgYcxAAwAkfMwAAAAgfcxAAwAkmMwAAAAgmcxAAwAktMwAAAAg" ++
    "tcxAAwAk0MwAAAAg0cxAAwAk7MwAAAAg7cxAAwAkCM0AAAAgCc1AAwAkJM0AAAAgJc1AAwAkQM0AAAAgQc1AAwAkXM0AAAAg" ++
    "Xc1AAwAkeM0AAAAgec1AAwAklM0AAAAglc1AAwAksM0AAAAgsc1AAwAkzM0AAAAgzc1AAwAk6M0AAAAg6c1AAwAkBM4AAAAg" ++
    "Bc5AAwAkIM4AAAAgIc5AAwAkPM4AAAAgPc5AAwAkWM4AAAAgWc5AAwAkdM4AAAAgdc5AAwAkkM4AAAAgkc5AAwAkrM4AAAAg" ++
    "rc5AAwAkyM4AAAAgyc5AAwAk5M4AAAAg5c5AAwAkAM8AAAAgAc9AAwAkHM8AAAAgHc9AAwAkOM8AAAAgOc9AAwAkVM8AAAAg" ++
    "Vc9AAwAkcM8AAAAgcc9AAwAkjM8AAAAgjc9AAwAkqM8AAAAgqc9AAwAkxM8AAAAgxc9AAwAk4M8AAAAg4c9AAwAk/M8AAAAg" ++
    "/c9AAwAkGNAAAAAgGdBAAwAkNNAAAAAgNdBAAwAkUNAAAAAgUdBAAwAkbNAAAAAgbdBAAwAkiNAAAAAgidBAAwAkpNAAAAAg" ++
    "pdBAAwAkwNAAAAAgwdBAAwAk3NAAAAAg3dBAAwAk+NAAAAAg+dBAAwAkFNEAAAAgFdFAAwAkMNEAAAAgMdFAAwAkTNEAAAAg" ++
    "TdFAAwAkaNEAAAAgadFAAwAkhNEAAAAghdFAAwAkoNEAAAAgodFAAwAkvNEAAAAgvdFAAwAk2NEAAAAg2dFAAwAk9NEAAAAg" ++
    "9dFAAwAkENIAAAAgEdJAAwAkLNIAAAAgLdJAAwAkSNIAAAAgSdJAAwAkZNIAAAAgZdJAAwAkgNIAAAAggdJAAwAknNIAAAAg" ++
    "ndJAAwAkuNIAAAAgudJAAwAk1NIAAAAg1dJAAwAk8NIAAAAg8dJAAwAkDNMAAAAgDdNAAwAkKNMAAAAgKdNAAwAkRNMAAAAg" ++
    "RdNAAwAkYNMAAAAgYdNAAwAkfNMAAAAgfdNAAwAkmNMAAAAgmdNAAwAktNMAAAAgtdNAAwAk0NMAAAAg0dNAAwAk7NMAAAAg" ++
    "7dNAAwAkCNQAAAAgCdRAAwAkJNQAAAAgJdRAAwAkQNQAAAAgQdRAAwAkXNQAAAAgXdRAAwAkeNQAAAAgedRAAwAklNQAAAAg" ++
    "ldRAAwAksNQAAAAgsdRAAwAkzNQAAAAgzdRAAwAk6NQAAAAg6dRAAwAkBNUAAAAgBdVAAwAkINUAAAAgIdVAAwAkPNUAAAAg" ++
    "PdVAAwAkWNUAAAAgWdVAAwAkdNUAAAAgddVAAwAkkNUAAAAgkdVAAwAkrNUAAAAgrdVAAwAkyNUAAAAgydVAAwAk5NUAAAAg" ++
    "5dVAAwAkANYAAAAgAdZAAwAkHNYAAAAgHdZAAwAkONYAAAAgOdZAAwAkVNYAAAAgVdZAAwAkcNYAAAAgcdZAAwAkjNYAAAAg" ++
    "jdZAAwAkqNYAAAAgqdZAAwAkxNYAAAAgxdZAAwAk4NYAAAAg4dZAAwAk/NYAAAAg/dZAAwAkGNcAAAAgGddAAwAkNNcAAAAg" ++
    "NddAAwAkUNcAAAAgUddAAwAkbNcAAAAgbddAAwAkiNcAAAAgiddAAwAksNfAAgA4y9cABgA0HvsAAAAMAP7gAQAMIP7gAQAM" ++
    "//4AAAAInv8gAAAM8P9gAQAI/QEBAAAM4AIBAAAMdgOBAAAMAAoBAAAUAQpBAAAMBQohAAAMDAphAAAMEAphAAAUFQpBAAAU" ++
    "GQqBAwAUOApBAAAMPwoBAAAM5QohAAAMJA1hAAAMaQ2BAAAMqw4hAAAMyw6BAAAM8A7hAQAMRg9BAQAMgg9hAAAMABABAAAw" ++
    "ARABAAAMAhABAAAwOBDBAQAMcBABAAAMcxAhAAAMfxBBAAAMghABAAAwsBBBAAAwsxBhAAAMtxAhAAAwuRAhAAAMvRABAAAo" ++
    "whABAAAMzRABAAAoABFBAAAMAxFhBAAUJxGBAAAMLBEBAAAwLRHhAAAMRBEBAAAURREhAAAwRxEBAAAUcxEBAAAMgBEhAAAM" ++
    "ghEBAAAwsxFBAAAwthEBAQAMvxEBAAAwwBEBAAAMwhEhAAAoyRFhAAAMzhEBAAAwzxEBAAAMLBJBAAAwLxJBAAAMMhIhAAAw" ++
    "NBJhAAAMPhIBAAAMQRIBAAAM3xIBAAAM4BJBAAAw4xLhAAAMABMhAAAMAhMhAAAwOxMhAAAMPhMBAAAMPxMBAAAwQBMBAAAM" ++
    "QRNhAAAwRxMhAAAwSxMhAAAwTRMBAAAMVxMBAAAMYhMhAAAwZhPBAAAMcBOBAAAMgBMhAQAUixMBAAAUjhMBAAAUkBOhBAAU" ++
    "uBMBAAAMuRMhAAAwuxOhAAAMwhMBAAAMxRMBAAAMxxNBAAAMyhMBAAAwzBMhAAAwzhNBAAAM0RMBAAAo0hMBAAAM4RMhAAAM" ++
    "NRRBAAAwOBThAAAMQBQhAAAwQhRBAAAMRRQBAAAwRhQBAAAMXhQBAAAMsBQBAAAMsRQhAAAwsxShAAAMuRQBAAAwuhQBAAAM" ++
    "uxQhAAAwvRQBAAAMvhQBAAAwvxQhAAAMwRQBAAAwwhQhAAAMrxUBAAAMsBUhAAAwshVhAAAMuBVhAAAwvBUhAAAMvhUBAAAw" ++
    "vxUhAAAM3BUhAAAMMBZBAAAwMxbhAAAMOxYhAAAwPRYBAAAMPhYBAAAwPxYhAAAMqxYBAAAMrBYBAAAwrRYBAAAMrhYhAAAw" ++
    "sBbhAAAMHRcBAAAMHhcBAAAwHxcBAAAMIhdhAAAMJhcBAAAwJxeBAAAMLBhBAAAwLxgBAQAMOBgBAAAwORghAAAMABnBAAAU" ++
    "CRkBAAAUDBnhAAAUFRkhAAAUGBnhAgAUMBkBAAAMMRmBAAAwNxkhAAAwOxlhAAAMPxkBAAAoQBkBAAAwQRkBAAAoQhkBAAAw" ++
    "QxkBAAAM0RlBAAAw1BlhAAAM2hkhAAAM3BlhAAAw4BkBAAAM5BkBAAAwABoBAAAUARohAQAMCxrhBAAUMxqhAAAMORoBAAAw" ++
    "OxphAAAMRxoBAAAMUBoBAAAUURqhAAAMVxohAAAwWRpBAAAMXBrhBAAUhBqhAAAoihqBAQAMlxoBAAAwmBohAAAMChsBAAAU" ++
    "YBsBAAAMYRsBAAAwYhtBAAAMZRsBAAAwZhsBAAAMZxsBAAAwLxwBAAAwMBzBAAAMOByhAAAMPhwBAAAwPxwBAAAMkhyhAgAM" ++
    "qRwBAAAwqhzBAAAMsRwBAAAwshwhAAAMtBwBAAAwtRwhAAAMMR2hAAAMOh0BAAAMPB0hAAAMPx3BAAAMRh0BAAAoRx0BAAAM" ++
    "ih2BAAAwkB0hAAAMkx0hAAAwlR0BAAAMlh0BAAAwlx0BAAAM8B0BAAAM8R0BAAAU8x4hAAAM9R4hAAAwAB8hAAAMAh8BAAAo" ++
    "Ax8BAAAwBB+BAQAUEh8hBAAUNB8hAAAwNh+BAAAMPh8hAAAwQB9BAAAMWh8BAAAMMDThAQAIQDQBAAAMRzTBAQAMHmFhAQAM" ++
    "KmFBAAAwLWFBAAAM8GqBAAAMMGvBAAAMY20BAAA4Z21hAAA4T28BAAAMUW/BBgAwj29hAAAM5G8BAAAM8G8hAAAMnbwhAAAM" ++
    "oLxhAAAIAM+hBQAMMM/BAgAMJ9EhAAAMZdGBAAAMbdGhAAAMc9HhAAAIe9HhAAAMhdHBAAAMqtFhAAAMQtJBAAAMUNJBAAAM" ++
    "W9IhAAAMX9IBAAAMgNIhAAAMANrBBgAMO9ohBgAMddoBAAAMhNoBAAAMm9qBAAAModrBAQAMAODBAAAMCOABAgAMG+DBAAAM" ++
    "I+AhAAAMJuCBAAAMj+ABAAAMMOHBAAAMruIBAAAM7OJhAAAM7ORhAAAM7uUhAAAM4+YBAAAM5uYBAAAM7uYhAAAM9eYBAAAM" ++
    "0OjBAAAMROnBAAAMBPABAAAQLPBhAAAQlPBhAQAQr/AhAAAQwPABAAAQz/AhAAAQ9vAhAQAQcPEhAAAQfvEhAAAQjvEBAAAQ" ++
    "kfEhAQAQr/HBBgAQ5vEhAwAsAfLBAQAQGvIBAAAQL/IBAAAQMvIBAQAQPPJhAAAQSfLBAgAQZvJhFwAQJPPhDQAQlvMhAAAQ" ++
    "mfNBAAAQnvNBCgAQ8/NBAAAQ9/NhAAAQ+/OBAAAMAPShHwAQ//TBBwAQSfWhAAAQUPXhAgAQb/UhAAAQc/XhAAAQh/UBAAAQ" ++
    "ivVhAAAQkPUBAAAQlfUhAAAQpPUhAAAQqPUBAAAQsfUhAAAQvPUBAAAQwvVBAAAQ0fVBAAAQ3PVBAAAQ4fUBAAAQ4/UBAAAQ" ++
    "6PUBAAAQ7/UBAAAQ8/UBAAAQ+vWhCgAQgPahCAAQy/bhAAAQ1fYBAgAQ6fYBAAAQ6/ahAAAQ8/aBAQAQ3PeBAgAQDPhhAAAQ" ++
    "SPjhAAAQWvihAAAQiPjhAAAQrvghAAAQvPhhAAAQwvihAQAQ2fjBBAAQDPnBBQAQPPkhAQAQR/kBFwAQWPrhAAAQbvohEgAQ" ++
    "APyhfwAQAADuAwAIIADuCwAMgADuDwAIAAHuHQAM8AHuwQEI";

fn decodeRanges() [range_count]Range {
    @setEvalBranchQuota(1000000);
    var bytes: [range_count * packed_record_bytes]u8 = undefined;
    std.base64.standard.Decoder.decode(&bytes, packed_ranges) catch {
        @compileError("invalid packed grapheme table");
    };
    const expected_digest = [_]u8{
        0xab, 0x60, 0xec, 0xbf, 0x3a, 0x48, 0x14, 0xb3,
        0xa5, 0x9b, 0xa4, 0xda, 0xce, 0x7c, 0x9e, 0x6c,
        0x33, 0xb1, 0x7b, 0xde, 0x77, 0x4b, 0x47, 0x78,
        0x14, 0x8a, 0xf4, 0xe5, 0x80, 0xee, 0x38, 0x9b,
    };
    var actual_digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&bytes, &actual_digest, .{});
    if (!std.mem.eql(u8, &actual_digest, &expected_digest)) {
        @compileError("grapheme table transcription digest mismatch");
    }
    var result: [range_count]Range = undefined;
    for (0..range_count) |range_index| {
        var value: u64 = 0;
        for (0..packed_record_bytes) |byte_index| {
            const shift: u6 = @intCast(byte_index * 8);
            value |= @as(u64, bytes[range_index * packed_record_bytes + byte_index]) << shift;
        }
        const start: u21 = @intCast(value & ((@as(u64, 1) << 21) - 1));
        const delta: u21 = @intCast((value >> 21) & ((@as(u64, 1) << 21) - 1));
        const category_value: Category = @fromBackingInt(@as(u4, @intCast(value >> 42)));
        result[range_index] = .{
            .start = start,
            .end = start + delta,
            .category = category_value,
        };
    }
    return result;
}

const ranges = decodeRanges();

pub fn category(code_point: u21) Category {
    if (code_point <= 0x7e) {
        if (code_point >= 0x20) return .any;
        if (code_point == '\n') return .lf;
        if (code_point == '\r') return .cr;
        return .control;
    }

    var low: usize = 0;
    var high: usize = ranges.len;
    while (low < high) {
        const middle = low + (high - low) / 2;
        const entry = ranges[middle];
        if (code_point < entry.start) {
            high = middle;
        } else if (code_point > entry.end) {
            low = middle + 1;
        } else {
            return entry.category;
        }
    }
    return .any;
}

pub fn isIncbLinker(code_point: u21) bool {
    return switch (code_point) {
        0x094d,
        0x09cd,
        0x0acd,
        0x0b4d,
        0x0c4d,
        0x0d4d,
        0x1039,
        0x17d2,
        0x1a60,
        0x1b44,
        0x1bab,
        0x1cf5,
        0x1cf6,
        0xa9c0,
        0xaaf6,
        0x10a3f,
        0x11133,
        0x113d0,
        0x1193e,
        0x11a3a,
        0x11a47,
        0x11a99,
        0x11f42,
        => true,
        else => false,
    };
}

comptime {
    @setEvalBranchQuota(10000);
    std.debug.assert(ranges.len == range_count);
    std.debug.assert(ranges[0].start == 0);
    std.debug.assert(ranges[ranges.len - 1].end <= 0x10ffff);
    for (ranges[1..], 1..) |entry, index| {
        std.debug.assert(entry.start > ranges[index - 1].end);
    }
}

test "Unicode 18 grapheme table decodes representative categories" {
    // Checking every category proves the packed record layout and enum order.
    try std.testing.expectEqual(Category.control, category(0x0001));
    try std.testing.expectEqual(Category.lf, category(0x000a));
    try std.testing.expectEqual(Category.cr, category(0x000d));
    try std.testing.expectEqual(Category.extend, category(0x0301));
    try std.testing.expectEqual(Category.extended_pictographic, category(0x00a9));
    try std.testing.expectEqual(Category.incb_consonant, category(0x0915));
    try std.testing.expectEqual(Category.prepend, category(0x0600));
    try std.testing.expectEqual(Category.regional_indicator, category(0x1f1e6));
    try std.testing.expectEqual(Category.spacing_mark, category(0x0903));
    try std.testing.expectEqual(Category.zwj, category(0x200d));
    try std.testing.expect(isIncbLinker(0x094d));
    try std.testing.expect(!isIncbLinker(0x200c));
}
