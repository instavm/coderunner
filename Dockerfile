# Node.js for the sandbox, taken from the official image. Images are pinned by
# digest; Dependabot keeps the digests current.
FROM node:22.23.4-bookworm-slim@sha256:4b150b48b4116e2a22f2c39cc27025fbf4f153e2078fd3b14d159fdb5c7279da AS node

# Use the specified standard Python 3.13.3 base image (Debian-based)
FROM python:3.13.17@sha256:4732b037ed90bd6965ebdc6e6564895b01e6687943d1f5b99f651d073a5ac6c2

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
ENV DEBIAN_FRONTEND=noninteractive

# Set working directory
WORKDIR /app

# Install system dependencies INCLUDING systemd
RUN apt-get update && apt-get install -y --no-install-recommends \
    systemd \
    sudo \
    curl \
    iproute2 \
    ffmpeg \
    bash \
    build-essential \
    procps \
    openssh-client \
    openssh-server \
    jq \
    kmod \
    cargo \
    xvfb \
    libnss3 \
    libnspr4 \
    libdbus-1-3 \
    libatk1.0-0 \
    libatk-bridge2.0-0 \
    libcups2 \
    libdrm2 \
    libxkbcommon0 \
    libatspi2.0-0 \
    libxcomposite1 \
    libxdamage1 \
    libxfixes3 \
    libxrandr2 \
    libgbm1 \
    libxshmfence1 \
    libasound2 \
    unzip \
    p7zip-full \
    bc \
    ripgrep \
    fd-find \
    sqlite3 \
    libsqlite3-dev \
    wkhtmltopdf \
    poppler-utils \
    tesseract-ocr \
    tesseract-ocr-eng \
    qrencode \
    default-jre \
 && apt-get clean && rm -rf /var/lib/apt/lists/*


# Copy requirements file (generated from requirements.in, every package pinned with hashes)
COPY ./requirements.txt /app/requirements.txt

# Install Python dependencies
# A slow index fetch otherwise fails the build as "No matching distribution" for a package that exists.
RUN pip install --retries 10 --timeout 60 --require-hashes -r requirements.txt


# Install the bash kernel spec for Jupyter (not working with uv)
RUN python -m bash_kernel.install


# Create application/jupyter directories (the user skills directory is a mount point for user-added skills)
RUN mkdir -p /app/uploads /app/jupyter_runtime /app/uploads/skills/user

# # Generate SSH host keys
# RUN ssh-keygen -A

# Clean systemd machine-id
RUN rm -f /etc/machine-id && touch /etc/machine-id

# --- Set environment variables for the application ---
ENV FASTMCP_HOST="0.0.0.0"
ENV FASTMCP_PORT="8222"


# Expose the FastAPI port
EXPOSE 8222

# Start the FastAPI application
# CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8002", "--workers", "1", "--no-access-log"]

# Ensure Node.js, npm (and npx) are set up
COPY --from=node /usr/local/bin/node /usr/local/bin/node
COPY --from=node /usr/local/lib/node_modules /usr/local/lib/node_modules
RUN ln -s ../lib/node_modules/npm/bin/npm-cli.js /usr/local/bin/npm \
 && ln -s ../lib/node_modules/npm/bin/npx-cli.js /usr/local/bin/npx



ENV PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# Browsers for the Playwright version in requirements.txt. The same package runs
# the Playwright server (entrypoint.sh), so client and server versions always match.
RUN python -m playwright install

# The application code last, so a change to it rebuilds only these small layers.
COPY ./server.py /app/server.py
COPY ./auth.py /app/auth.py
COPY ./shell_session.py /app/shell_session.py
COPY ./desktop.py /app/desktop.py
COPY ./terminal.py /app/terminal.py
# The sandbox's own computer (Xfce on a VNC screen, and Google Chrome): build with --build-arg DESKTOP=1 (install.sh
# does for the assistant); the daemon installs it by itself into a sandbox without one.
ARG DESKTOP=0
COPY ./desktop-setup.sh /tmp/desktop-setup.sh
RUN if [ "$DESKTOP" = "1" ]; then bash /tmp/desktop-setup.sh; fi && rm /tmp/desktop-setup.sh
# Public skills are baked into the image
COPY ./skills/public /app/uploads/skills/public

# Copy the entrypoint script into the image
COPY entrypoint.sh /entrypoint.sh

# Make the entrypoint script executable
RUN chmod +x /entrypoint.sh






# Use the entrypoint script
ENTRYPOINT ["/entrypoint.sh"]
