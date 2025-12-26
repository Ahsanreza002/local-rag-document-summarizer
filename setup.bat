@echo off
echo ==============================
echo Starting Local RAG Application
echo ==============================

REM Create virtual environment if not exists
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

REM Upgrade pip
echo Upgrading pip...
python -m pip install --upgrade pip

REM Install required packages
echo Installing dependencies...
pip install -r requirements.txt

REM Run Streamlit App
echo Starting Streamlit App...
