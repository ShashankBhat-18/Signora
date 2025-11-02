# Signora Quick Run Script
# Run this script to start Signora with all prerequisites

Write-Host "=================================" -ForegroundColor Cyan
Write-Host "  SIGNFORA QUICK START" -ForegroundColor Cyan
Write-Host "=================================" -ForegroundColor Cyan
Write-Host ""

# Check if requirements are installed
Write-Host "Checking dependencies..." -ForegroundColor Yellow
try {
    python -c "import streamlit, torch, transformers, whisper" 2>$null
    Write-Host "[OK] Core dependencies found" -ForegroundColor Green
} catch {
    Write-Host "[WARN] Installing dependencies..." -ForegroundColor Yellow
    Write-Host "Please run: pip install -r requirements-essential.txt" -ForegroundColor Yellow
    Write-Host ""
}

# Check spaCy model
Write-Host "Checking spaCy model..." -ForegroundColor Yellow
try {
    python -c "import spacy; nlp = spacy.load('en_core_web_sm')" 2>$null
    Write-Host "[OK] spaCy model found" -ForegroundColor Green
} catch {
    Write-Host "[WARN] Installing spaCy model..." -ForegroundColor Yellow
    python -m spacy download en_core_web_sm
    Write-Host ""
}

# Check if data exists
if (Test-Path "data\medical_phrasebook.csv") {
    Write-Host "[OK] Medical phrasebook found" -ForegroundColor Green
} else {
    Write-Host "[INFO] Generating medical phrasebook..." -ForegroundColor Blue
    python -m src.dataset_preparation
    Write-Host ""
}

Write-Host ""
Write-Host "Starting Signora app..." -ForegroundColor Cyan
Write-Host "App will open in your browser automatically" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the app" -ForegroundColor Yellow
Write-Host ""

# Run the app
streamlit run app/streamlit_app.py

