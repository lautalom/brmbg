# `.rmbg` v1 Weight and Op-Graph Format

All integers and floating-point values are little-endian. All checksums use standard IEEE CRC-32 (`0xEDB88320`, same as `zlib.crc32(data) & 0xFFFFFFFF`).

## File layout

1. File header: 64 bytes at offset `0`.
2. Slot table: `num_slots * 16` bytes at offset `64`.
3. Tensor table: `tensor_count * 96` bytes immediately after the slot table.
4. Op table: `op_count * 64` bytes immediately after the tensor table.
5. Tables CRC-32: 4 bytes (`u32`) at offset `tables_end`, covering bytes `[64 .. tables_end]`.
6. Zero padding up to `data_start = align_up(tables_end + 4, 16384)`.
7. Weight data section starting at `data_start`. Every tensor offset is 64-byte aligned and `>= data_start`.
8. Zero padding at EOF so `file_len % 16384 == 0` (Apple Silicon VM page size for zero-copy `MTLBuffer` wrapping).

## Header (64 bytes, offset 0)

| Offset | Size | Type | Field | Notes |
| --- | --- | --- | --- | --- |
| `0` | `8` | `[u8; 8]` | `magic` | ASCII `"RMBGWT01"` |
| `8` | `4` | `u32` | `version` | `1` |
| `12` | `4` | `u32` | `arch_id` | `1` (`ISNet-general-use-FP16-NHWC`) |
| `16` | `4` | `u32` | `input_h` | `1024` |
| `20` | `4` | `u32` | `input_w` | `1024` |
| `24` | `12` | `[f32; 3]` | `norm_mean` | RGB normalization mean |
| `36` | `12` | `[f32; 3]` | `norm_std` | RGB normalization std |
| `48` | `4` | `u32` | `tensor_count` | Number of tensor table entries |
| `52` | `4` | `u32` | `op_count` | Number of op table entries |
| `56` | `4` | `u32` | `num_slots` | Number of static activation buffer slots |
| `60` | `4` | `u32` | `header_crc32` | CRC-32 of bytes `[0 .. 60]` |

## Slot table entry (16 bytes)

| Offset | Size | Type | Field | Notes |
| --- | --- | --- | --- | --- |
| `0` | `8` | `u64` | `max_bytes` | Minimum GPU buffer allocation in bytes |
| `8` | `4` | `u32` | `max_c` | Maximum channel count stored in this slot |
| `12` | `4` | `u32` | `flags` | Bit 0: input slot (`FP16 NHWC` with `C=4`); bit 1: logit output slot (`FP32`) |

## Tensor table entry (96 bytes)

| Offset | Size | Type | Field | Notes |
| --- | --- | --- | --- | --- |
| `0` | `56` | `[u8; 56]` | `name` | NUL-padded UTF-8 tensor name |
| `56` | `2` | `u16` | `dtype` | `1 = FP16`, `2 = FP32` |
| `58` | `2` | `u16` | `ndims` | Active dimension count (`1..=4`) |
| `60` | `4` | `u32` | `crc32` | CRC-32 of the `nbytes` tensor payload |
| `64` | `16` | `[u32; 4]` | `dims` | Tensor shape (unused trailing entries `0`) |
| `80` | `8` | `u64` | `offset` | Absolute file offset (`>= data_start`, `offset % 64 == 0`) |
| `88` | `8` | `u64` | `nbytes` | Payload size in bytes |

## Op table entry (64 bytes)

| Offset | Size | Type | Field | Notes |
| --- | --- | --- | --- | --- |
| `0` | `2` | `u16` | `op_type` | `1=CONV2D`, `2=MAXPOOL2D`, `3=UPSAMPLE_BILINEAR`, `4=CONCAT`, `5=ADD`, `6=SIGMOID` |
| `2` | `2` | `u16` | `flags` | Bit 0: `FUSE_RELU`, bit 1: `ALIGN_CORNERS`, bit 2: `HALF_PIXEL`, bit 3: `OUTPUT_FP32`, bit 4: `CONV_IN_4CH`, bit 5: `CONV_OUT_1CH` |
| `4` | `2` | `i16` | `in0_slot` | Primary input slot index |
| `6` | `2` | `i16` | `in1_slot` | Secondary input slot index (`-1` if unused; concat and add need it) |
| `8` | `2` | `i16` | `out_slot` | Output slot index |
| `10` | `2` | `i16` | `reserved` | `0` |
| `12` | `4` | `i32` | `w_tensor` | Weight tensor index (`-1` if unused; convolutions need it) |
| `16` | `4` | `i32` | `b_tensor` | Bias tensor index (`-1` if unused; convolutions need it) |
| `20` | `2` | `u16` | `kh` | Kernel height |
| `22` | `2` | `u16` | `kw` | Kernel width |
| `24` | `2` | `u16` | `sh` | Stride height |
| `26` | `2` | `u16` | `sw` | Stride width |
| `28` | `2` | `u16` | `ph` | Top padding |
| `30` | `2` | `u16` | `pw` | Left padding |
| `32` | `2` | `u16` | `dh` | Dilation height |
| `34` | `2` | `u16` | `dw` | Dilation width |
| `36` | `2` | `u16` | `h_in` | Input height |
| `38` | `2` | `u16` | `w_in` | Input width |
| `40` | `2` | `u16` | `c_in` | Input channels (for `CONCAT`, channels of `in0`) |
| `42` | `2` | `u16` | `h_out` | Output height |
| `44` | `2` | `u16` | `w_out` | Output width |
| `46` | `2` | `u16` | `c_out` | Output channels |
| `48` | `2` | `u16` | `in1_c` | For `CONCAT`, channels of `in1`; otherwise `0` |
| `50` | `2` | `u16` | `pad_bottom` | Bottom padding (for asymmetric padding) |
| `52` | `2` | `u16` | `pad_right` | Right padding (for asymmetric padding) |
| `54` | `2` | `u16` | `groups` | `1` for standard convolution |
| `56` | `8` | `[u8; 8]` | `reserved2` | All zero |

## Activation and weight layouts

All internal activation slots are `NHWC` FP16 (`C` stored tightly as `c_slot`, where ISNet internal layers use multiples of 16 and the input slot stores 4 channels `[R, G, B, 0]`).

- General `CONV2D` (`flags` has neither `CONV_IN_4CH` nor `CONV_OUT_1CH`):
  Weight tensor is FP16 `[K, N]` row-major where `K = kh * kw * c_in` and `N = align_up(c_out, 8)`. For index `(ky, kx, ci, co)` the flat index is `(((ky * kw) + kx) * c_in + ci) * N + co`.
- `CONV_IN_4CH` (`conv_in`, `c_in = 3`, input buffer has stride 4):
  Weight tensor is FP16 `[c_out, kh, kw, 4]` with the 4th channel zeroed.
- `CONV_OUT_1CH` (`side1`, `c_out = 1`):
  Weight tensor is FP16 `[c_out, kh, kw, c_in]`.
- Bias tensors: FP32 `[c_out]` (`dtype = 2`, `ndims = 1`).
