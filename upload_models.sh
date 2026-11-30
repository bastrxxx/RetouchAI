#!/bin/bash
# Tải bộ mô hình RetouchAI lên kho Hugging Face của bạn.
# Cách dùng:   ./upload_models.sh TEN_TAI_KHOAN/RetouchAI-models
# Trước đó đăng nhập một lần:   .venv/bin/hf auth login   (dán token có quyền "write")
set -e
cd "$(dirname "$0")"
REPO="${1:?Thiếu tên kho, ví dụ: ./upload_models.sh ten-cua-ban/RetouchAI-models}"
HF=.venv/bin/hf
$HF auth whoami >/dev/null || { echo "Chưa đăng nhập: chạy  $HF auth login  trước."; exit 1; }
# Kho công khai để bộ cài tải được mà không cần nhúng token. Đã có kho thì bỏ qua bước tạo.
$HF repos create "$REPO" --type model --no-private --exist-ok
# Tải lên (~10,2GB; nếu bị ngắt, chạy lại lệnh: tệp đã lên rồi sẽ được bỏ qua)
$HF upload "$REPO" RetouchAI-models . --repo-type model --commit-message "RetouchAI models v1"
echo "Xong: https://huggingface.co/$REPO"
