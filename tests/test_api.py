from fastapi.testclient import TestClient
from api.server import app
import pytest
from . import conftest
import requests
from src.api.server import app

client = TestClient(app=app)

"""
def test_alive():
    response=client.get("/health")
    return response
"""  #to do : liveness test
    
def test_user_request():
    response = client.post(
        "/generate",
        json={"prompt": "I like sushi because"}
    )

    assert response.status_code == 200
    assert response.text.strip() != ""