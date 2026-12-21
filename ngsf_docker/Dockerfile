FROM python:3.11

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt 

RUN git clone --depth 1 --branch speedup-redshift-fit \
	https://github.com/TiDES-4MOST/NGSF.git \
&& cd NGSF                 \
&& pip install . \
&& chmod +x run_ngsf.py

COPY . .

CMD ["uvicorn", "ngsf_api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1" ,"--log-level", "debug"]
