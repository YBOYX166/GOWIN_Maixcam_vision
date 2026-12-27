// OP20 remains the only inner message. Reconstruct one bounded raw LZ4
// block and verify the entire header + body before the existing OP20 parser.
function makeTextureReader() {
  const M = 1280 * 720, gray = 52 + M, color = gray + M / 8;
  const table = new Uint32Array(1024);
  for (let i=0; i<256; ++i) {
    let word = i;
    for (let j=0; j<32; ++j) {
      word = (word >>> 1) ^ ((word & 1) ? 0xedb88320 : 0);
      if ((j & 7) === 7) table[(j >>> 3) * 256 + i] = word;
    }
  }
  function checksum(src) {
    // OP20 header and both output sizes are divisible by four.
    let h = 0xffffffff;
    for (let i=0; i<src.length; i+=4) {
      h = table[768 + ((h & 255) ^ src[i])] ^
          table[512 + (((h >>> 8) & 255) ^ src[i+1])] ^
          table[256 + (((h >>> 16) & 255) ^ src[i+2])] ^
          table[(h >>> 24) ^ src[i+3]];
    }
    return (~h) >>> 0;
  }
  const banks = [null, null];
  function read(data, held) {
    if (data.byteLength < 12 || data.byteLength > color) throw Error("画面包长度异常");
    const header = new DataView(data);
    const id = header.getUint32(0, true);
    if (id === 0x3032504f) return data; // OP20 fallback, still parsed downstream
    const n = header.getUint32(4, true);
    if (id !== 0x31325a4f || (n !== gray && n !== color) || data.byteLength >= n)
      throw Error("压缩标记或尺寸异常");
    // Ingress rejects a third packet before it can overwrite either bank.
    // The previous pending texture can also be an uncompressed browser buffer.
    const bank = banks[0] && banks[0].buffer === held ? 1 : 0;
    if (!banks[bank] || banks[bank].length !== n) banks[bank] = new Uint8Array(n);
    const raw = banks[bank], src = new Uint8Array(data);
    let i=12, j=0;
    while (i < src.length) {
      const token = src[i++];
      let len = token >>> 4;
      if (len === 15) {
        let ext;
        do {
          if (i >= src.length) throw Error("字面长度缺失");
          len += ext = src[i++];
        } while (ext === 255);
      }
      if (i + len > src.length || j + len > n) throw Error("字面段越界");
      if (len >= 16) { raw.set(src.subarray(i, i+len), j); j += len; i += len; }
      else for (let k=0; k<len; ++k) raw[j++] = src[i++];
      if (i === src.length) {
        if (len < 5 || j !== n || checksum(raw) !== header.getUint32(8, true))
          throw Error("画面校验失败");
        return raw.buffer;
      }
      if (i + 2 > src.length || n - j < 12) throw Error("匹配尾部缺失");
      const off = src[i] | (src[i+1] << 8);
      i += 2;
      if (off === 0 || off > j) throw Error("压缩回指无效");
      len = (token & 15) + 4;
      if (len === 19) {
        let ext;
        do {
          if (i >= src.length) throw Error("回指长度缺失");
          len += ext = src[i++];
        } while (ext === 255);
      }
      if (j + len > n - 5) throw Error("解压越界");
      // LZ4 supports references overlapping their destination. A typed
      // array bulk copy alone would read bytes from an earlier exposure.
      if (off === 1 && len >= 16) {
        raw.fill(raw[j-1], j, j+len);
        j += len;
      } else if (len >= 32 && len <= off) {
        raw.copyWithin(j, j-off, j-off+len);
        j += len;
      } else {
        const stop = j + len;
        for (; j<stop; ++j) raw[j] = raw[j-off];
      }
    }
    throw Error("压缩画面不完整");
  }
  return read;
}
