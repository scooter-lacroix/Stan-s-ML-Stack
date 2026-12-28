//! Exact loader inventory derived from the owner's Linux x86-64 binary archive.
//! No private fork source or redistributed binaries are included.
//! Release: https://github.com/scooter-lacroix/Stan-s-ML-Stack/releases/tag/llama-hip-8317454b64456fd372b21f6218f435376578b49c
//! The archive SHA-256 is independently checked before deriving this inventory.

pub(super) const SERVER: (&str, u64, &str) = (
    "llama-server",
    17864,
    "64180f44cc5afbe0b4a73fb2051f8bc7ce3e0c085355f9565b7f8b83fbf8f86c",
);
pub(super) const LIBRARIES: &[(&str, u64, &str)] = &[
    (
        "libggml-base.so.0.27.0",
        954104,
        "5194d2c2d3b33548c42b622652408ce04cb20e59dda5b51bc402799a69762f96",
    ),
    (
        "libggml-cpu.so.0.27.0",
        1543072,
        "2eb3e98b8f35c8beba33cbc37f70d34b1cf39289d4cc698527b42d07e2052598",
    ),
    (
        "libggml-hip.so.0.27.0",
        178760384,
        "34a545be31413ec2a61f4a038c2eae63976ba01e2498417bdf3fe47aaf1d712c",
    ),
    (
        "libggml-rpc.so.0.27.0",
        319736,
        "263c36fcae70cf0f54eb120f21480542b2fa1ea6d684df1d4a97f3cc9c681513",
    ),
    (
        "libggml.so.0.27.0",
        55440,
        "83f989b3434dfb475c0cb0c9b5afe3b1a2654d26c98179cd5172cc54f725991f",
    ),
    (
        "libllama-batched-bench-impl.so",
        48904,
        "1e15137d42ed357042863732cab22e60c46aa3291abbaaeae51cf1e245108312",
    ),
    (
        "libllama-bench-impl.so",
        490560,
        "d6e90bfb6a568bb9c4c7a3993cc2c37c43cb7cfb81251c27eb4c6e220d67c77d",
    ),
    (
        "libllama-cli-impl.so",
        281056,
        "4cf9b3f5ae029fbc80b00bf34ae506040348445985987b32c0ca4acc18574428",
    ),
    (
        "libllama-common.so.0.7.0",
        6805792,
        "229e7033d91b089af28d524374ab2e717e5e09ba67c231f2a3e0a48cab38cc60",
    ),
    (
        "libllama-completion-impl.so",
        144976,
        "9b866cd2d84c282b58d317a799e7cbbcb7283e217001268c4eda1148be0e6cdf",
    ),
    (
        "libllama-fit-params-impl.so",
        39760,
        "041838578503cabae2fb5b72972d68a31a465bfbcc01dad94f1104a219bb9b01",
    ),
    (
        "libllama-perplexity-impl.so",
        171912,
        "60690a65f59deaf7a5bd891f79cdef567ac04b862f39001def42322f495922e7",
    ),
    (
        "libllama-quantize-impl.so",
        81840,
        "d120d519ef12400e2657784d77a7fa9bedd3f268801533e2d82625d31474f073",
    ),
    (
        "libllama-server-impl.so",
        4678816,
        "51c1021df35a705e9653c8172db8288cfb7b29acb996e59cd6b5b8b5bba79f5d",
    ),
    (
        "libllama.so.0.7.0",
        5873392,
        "3c5e24da70f535c37d36cbffbe387569aae8d9d51b00e7ff68c425682ef4c204",
    ),
    (
        "libmtmd.so.0.7.0",
        2047152,
        "5e4c83d5fde4907edea849625e56378225d6cae271877877f100fa886c4545e5",
    ),
];
pub(super) const LIBRARY_LINKS: &[(&str, &str)] = &[
    ("libggml-base.so", "libggml-base.so.0"),
    ("libggml-base.so.0", "libggml-base.so.0.27.0"),
    ("libggml-cpu.so", "libggml-cpu.so.0"),
    ("libggml-cpu.so.0", "libggml-cpu.so.0.27.0"),
    ("libggml-hip.so", "libggml-hip.so.0"),
    ("libggml-hip.so.0", "libggml-hip.so.0.27.0"),
    ("libggml-rpc.so", "libggml-rpc.so.0"),
    ("libggml-rpc.so.0", "libggml-rpc.so.0.27.0"),
    ("libggml.so", "libggml.so.0"),
    ("libggml.so.0", "libggml.so.0.27.0"),
    ("libllama-common.so", "libllama-common.so.0"),
    ("libllama-common.so.0", "libllama-common.so.0.7.0"),
    ("libllama.so", "libllama.so.0"),
    ("libllama.so.0", "libllama.so.0.7.0"),
    ("libmtmd.so", "libmtmd.so.0"),
    ("libmtmd.so.0", "libmtmd.so.0.7.0"),
];
