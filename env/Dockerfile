FROM nvidia/cuda:11.8.0-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get upgrade -y && apt-get install -y \
        wget \
        python3 \
        python3-pip
RUN ln -s /usr/bin/python3 /usr/bin/python
RUN pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
RUN pip3 install lightning
RUN pip3 install pandas
RUN pip3 install pyarrow
RUN pip3 install scikit-learn
RUN pip3 install wandb
RUN pip3 install matplotlib
RUN pip3 install seaborn
RUN pip3 install chardet
RUN pip3 install rdkit==2024.9.6
RUN pip3 install lightgbm==4.6.0
RUN pip3 install tqdm==4.67.1
RUN pip3 install pyarrow==20.0.0
RUN pip3 install dask==2025.4.1
RUN pip3 install umap-learn==0.5.7
RUN pip3 install wandb==0.19.11
RUN pip3 install polars==1.30.0