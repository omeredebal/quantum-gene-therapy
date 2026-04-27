#!/bin/bash
echo "🧬 QuantumGene CRISPR AI Platform"
echo "=================================="

# Backend
echo "▶ Backend başlatılıyor..."
cd backend
pip install -r requirements.txt -q
python server.py &
BACKEND_PID=$!
echo "  API: http://localhost:5050 (PID: $BACKEND_PID)"

sleep 1

# Frontend
echo "▶ Frontend başlatılıyor..."
cd ../frontend
python3 -m http.server 3000 &
FRONTEND_PID=$!
echo "  UI:  http://localhost:3000 (PID: $FRONTEND_PID)"

echo ""
echo "✅ Platform hazır!"
echo "   Tarayıcıda açın: http://localhost:3000"
echo ""
echo "Durdurmak için: kill $BACKEND_PID $FRONTEND_PID"

wait
