# Data Folder

Place your financial PDF documents in this folder before running ingestion.

## Documents Used in This Project

| File | Description | Source |
|------|-------------|--------|
| `Apple-Q4-2024-As-Filed.pdf` | Apple Inc. 10-K Annual Report (FY 2024) | [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000320193&type=10-K&dateb=&owner=include&count=10) |
| `Nvidia 2025.pdf` | NVIDIA Corporation 10-K Annual Report (FY 2025) | [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001045810&type=10-K&dateb=&owner=include&count=10) |
| `pepsi2024.pdf` | PepsiCo Inc. 10-K Annual Report (FY 2024) | [SEC EDGAR](https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0000077476&type=10-K&dateb=&owner=include&count=10) |

## How to Obtain the Documents

1. Go to the SEC EDGAR links above
2. Click on the most recent 10-K filing
3. Download the full document as PDF
4. Place it in this `data/` folder

Alternatively, you can use any company financial PDF (earnings reports, annual reports, 10-K filings, etc.).

## After Adding Documents

Run the ingestion pipeline from the project root:

```bash
python -m rag.ingest
```

> **Note:** PDF files are excluded from git via `.gitignore` to keep the repository lightweight.
