# Inspection Station

A Flask-based inspection application with voice-recognition support
using `faster-whisper`.

This README focuses on running the application with **Docker Compose**,
so you can build and start the application with one command without
manually installing the Python dependencies on your host computer.

## Quick start with Docker

### 1. Prerequisites

Install and start [Docker
Desktop](https://www.docker.com/products/docker-desktop/)
(Windows/macOS) or Docker Engine with the Docker Compose plugin (Linux).

Verify that Docker is available:

``` bash
docker --version
docker compose version
```

### 2. Check the project files

Make sure these files are in the repository root:

``` text
Inspection_Station/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── app.py
├── requirements.txt
├── inspections/
├── inspectors/
├── plans/
├── static/
└── templates/
```

The `Dockerfile`, `docker-compose.yml`, and `.dockerignore` are the
Docker setup files. Keep `app.py` and `requirements.txt` in the project
root as expected by the supplied Docker configuration.

### 3. Build and start the application

Open a terminal in the project root directory and run:

``` bash
docker compose up --build
```

Docker Compose will:

1.  Build the image using the repository's `Dockerfile`.
2.  Install the Python packages listed in `requirements.txt`.
3.  Start the Flask application inside a container.
4.  Publish container port `5000` on host port `5000`.

The first build or first application start can take longer because
dependencies and the `faster-whisper` model may need to be downloaded.

### 4. Open the application

When the container is running, open:

**http://localhost:5000**

To access the application from another device on the same network, use
the host computer's local IP address and port `5000`, subject to your
firewall settings.

## Useful Docker commands

Run the application in the background:

``` bash
docker compose up -d --build
```

View live application logs:

``` bash
docker compose logs -f
```

View running containers:

``` bash
docker compose ps
```

Stop the application:

``` bash
docker compose down
```

Stop and remove the containers and Compose network (persistent named
volumes are retained unless explicitly removed):

``` bash
docker compose down
```

Rebuild the image after changing dependencies or Docker configuration:

``` bash
docker compose up --build
```

## Data persistence

The Compose configuration mounts these project folders into the
container:

-   `inspections/`
-   `plans/`
-   `inspectors/`

Files written to these mounted folders remain in the corresponding host
folders when the container is stopped or recreated.

The Compose configuration also uses a named Docker volume for the
Hugging Face model cache, helping avoid repeated model downloads when
the container is recreated.

## Configuration notes

-   The application is published at `http://localhost:5000`.
-   The Flask server must bind to `0.0.0.0` inside the container so the
    published port can be reached from the host.
-   The supplied Dockerfile starts the application using
    `from app import app`. If the Flask application object has a
    different module or variable name in your checkout, update the
    Dockerfile and the Compose command to match it.
-   Do not commit passwords, API keys, access tokens, or other secrets.
    Keep local `.env` files out of the Docker build context;
    `.dockerignore` excludes them.

## Troubleshooting

### Port 5000 is already in use

Stop the other process using port `5000`, or change the host side of the
port mapping in `docker-compose.yml`. For example, `"5001:5000"` makes
the application available at `http://localhost:5001`.

### View the startup error

``` bash
docker compose logs -f
```

### Rebuild after changing requirements

``` bash
docker compose down
docker compose build --no-cache
docker compose up
```

### Check the container status

``` bash
docker compose ps
```

## Run without Docker (optional)

For local development, create and activate a Python virtual environment,
install the requirements, and start the application using the project's
normal Python entry point. For example:

``` bash
python -m venv .venv
```

Windows PowerShell:

``` powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

``` bash
source .venv/bin/activate
```

Install dependencies and run:

``` bash
pip install -r requirements.txt
python app.py
```

Docker is the recommended quick-start method when you want a consistent,
containerized setup.

## License

Add the project's license and attribution details here if applicable.
