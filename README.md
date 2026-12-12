# Pump Condition Monitoring & Diagnostic System

An open-source, browser-based prototype for pump condition monitoring and vibration analysis.

## Initial scope
- Pump and motor asset register
- CSV vibration waveform upload
- Time waveform and FFT spectrum
- RMS, peak, peak-to-peak and crest factor
- Synthetic test signals for unbalance, harmonics and broadband noise
- Standards-aware assessment framework with traceable calculation methods
- No claim of certification or automatic definitive fault diagnosis

## Online development
This project is designed for browser-based development using GitHub Codespaces and deployment using Streamlit Community Cloud.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## CSV format
The initial waveform uploader accepts a CSV containing one acceleration column (in m/s² or g) and a sampling frequency entered in the application. Additional axes and metadata will be added in later releases.

## Engineering limitations
Results are for learning and prototype validation. Do not use this prototype as the sole basis for machinery acceptance, protection trips, safety decisions or maintenance release. Confirm applicable standards, machine class, measurement location, sensor calibration, sampling configuration and operating conditions before interpreting field measurements.
