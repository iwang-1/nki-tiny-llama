FROM python:3.12-slim
RUN pip install --no-cache-dir "nki==0.8.0+44686950052.g5b291982" numpy --extra-index-url https://pip.repos.neuron.amazonaws.com
