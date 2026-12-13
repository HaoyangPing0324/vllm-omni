# Wan VAE spatial padding checks on NVIDIA H20

Evidence for vllm-project/vllm-omni issue #10956. The base revision is 679f2c71958c0988f610b3aa2f137d2341b175b7 and src is 0386d1800e611ade098b80733d4162ef6ab93e93. These are synthetic decoder outputs from a randomly initialized AutoencoderKLWan, seed 144. They show numerical parity and are not quality samples from a trained checkpoint.

The raw BF16 arrays are contiguous NCTHW (1, 3, 9, height, width). The H.264 previews show the 9 frames at 9 fps for 1 second. See SHA256SUMS for both revisions. Use the raw arrays for byte comparisons.

The numbered logs record two runs of each revision in ABBA order with real.py bfloat16. The separate artifact.py bfloat16 run produced base.log, src.log and the files summarized in export.log with peak memory in bytes. The output hashes match the timing runs. See encode.py for preview generation.
