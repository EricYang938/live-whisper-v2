# Live Whisper v2

Pi 5 上運行的本機會議逐字稿服務：Zipformer 提供即時字幕，faster-whisper `small` 產生最終逐字稿，並以本機聲紋分群標示 A／B／C 講者。

在Raspberry Pi 5架設會議記錄系統，本地端可在隔離內網運作比起Web或App較安全

## 功能

- 即時錄音與音檔匯入（MP3/AAC/OPUS/M4A）
- 繁中、中英混雜語音轉錄；最終模型為 `small / CPU INT8`
- 逐字稿含 `[HH:MM:SS - HH:MM:SS] A：文字`
- 場景詞庫下拉：商業、醫學、科技／工程、影視、日常生活／公共事務
- 每個場景固定 10 個詞（5 個日常通用詞＋5 個領域常用詞）；選擇與詞庫快照會保存於該次 session
- 自訂公司詞庫、回饋規則、SQLite 稽核紀錄

完整規格請見 [docs/20261207_Live_Whisper_v2_規格書_v1.1.md](docs/20261207_Live_Whisper_v2_規格書_v1.1.md)。

## 部署

服務目錄：`/home/user/live-whisper-v2`
服務：`live-whisper-v2.service`
入口：`https://<Pi-5-IP>:8444`

```bash
sudo systemctl restart live-whisper-v2
curl -k https://127.0.0.1:8444/api/health
```

機密、憑證、SQLite 資料庫、語音檔、模型與私鑰不納入版本庫。
