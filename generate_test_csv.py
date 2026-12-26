"""
Optional script to generate a ~120 MB test CSV file without building it in RAM.
توليد ملف CSV تجريبي بحجم ~120 ميجا بايت عن طريق الكتابة سطر بسطر عشان ما يملاش الرامات.
"""

import csv
import os
import random
import sys
import time


def generate_csv(output_path: str = "test_120mb.csv", target_mb: int = 120) -> None:
    target_bytes = target_mb * 1024 * 1024
    # أسماء الأعمدة التجريبية (أي أعمدة تنفع، البرنامج مش بيعتمد على أعمدة معينة)
    headers = ["row_id", "timestamp", "symbol", "price", "volume", "status", "note"]
    symbols = ["AAPL", "GOOG", "MSFT", "AMZN", "TSLA", "META", "NVDA"]
    statuses = ["OK", "WARN", "INFO", "TRADE"]

    start_time = time.perf_counter()
    bytes_written = 0
    row_id = 0

    # نفتح الملف بـ newline='' عشان ما يحصلش سطور فاضية زيادة في ويندوز
    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        bytes_written += sum(len(h) for h in headers) + len(headers) + 1

        # بنكتب دفعات (batches) من غير ما نخزن الملف كله في الرام
        batch = []
        batch_size = 5000
        while bytes_written < target_bytes:
            row_id += 1
            sym = symbols[row_id % len(symbols)]
            st = statuses[row_id % len(statuses)]
            price = f"{100 + (row_id % 500) + random.random():.2f}"
            vol = str(100 + (row_id * 7) % 10000)
            ts = f"2026-01-{(row_id % 28) + 1:02d}T{(row_id % 24):02d}:{(row_id % 60):02d}:00Z"
            note = f"sample_log_entry_number_{row_id}_for_raid_storage_benchmark"
            row = [row_id, ts, sym, price, vol, st, note]
            batch.append(row)

            # حساب تقريبي لحجم السطر عشان نوقف عند 120 ميجا بالظبط
            bytes_written += sum(len(str(x)) for x in row) + len(row) + 1

            if len(batch) >= batch_size:
                writer.writerows(batch)
                batch.clear()

        if batch:
            writer.writerows(batch)

    actual_mb = os.path.getsize(output_path) / (1024 * 1024)
    elapsed = time.perf_counter() - start_time
    print(f"Created {output_path} ({actual_mb:.2f} MB, {row_id:,} rows) in {elapsed:.2f}s")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "test_120mb.csv"
    mb = int(sys.argv[2]) if len(sys.argv) > 2 else 120
    generate_csv(out, mb)
