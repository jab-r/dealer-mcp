#!/bin/bash
set -e

BASE="https://storage.loxation.com/downloads/dealer-mcp/v0.1.0"
DIR="dealer-mcp"

echo "Installing dealer-mcp..."
mkdir -p "$DIR" && cd "$DIR"

echo "Downloading binary..."
curl -LO "$BASE/dealer-mcp-darwin-arm64.tar.gz"
tar xzf dealer-mcp-darwin-arm64.tar.gz && rm dealer-mcp-darwin-arm64.tar.gz

echo "Downloading data (2.4 GB in 10 parts)..."
for p in aa ab ac ad ae af ag ah ai aj; do
  echo "  part $p..."
  curl -LO "$BASE/dealer-mcp-data.tar.gz.part_$p"
done

echo "Reassembling and extracting..."
cat dealer-mcp-data.tar.gz.part_* > dealer-mcp-data.tar.gz
rm dealer-mcp-data.tar.gz.part_*
tar xzf dealer-mcp-data.tar.gz && rm dealer-mcp-data.tar.gz

echo ""
echo "Done! Run with:"
echo "  cd $DIR"
echo "  ./dealer-mcp \\"
echo "    --tbox snomed_umls_tbox.bin \\"
echo "    --model sapbert/onnx/model_quantized.onnx \\"
echo "    --tokenizer sapbert/tokenizer.json \\"
echo "    --index snomed_index/ \\"
echo "    --labels concept_labels.tsv"
