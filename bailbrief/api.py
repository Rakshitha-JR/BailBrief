"""Flask entry point for the BailBrief starter page and health check."""

from flask import Flask

from .config import Config


def create_app() -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)
    app.config.from_prefixed_env(prefix="BAILBRIEF")
    app.logger.setLevel(app.config["LOG_LEVEL"])

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    return app
