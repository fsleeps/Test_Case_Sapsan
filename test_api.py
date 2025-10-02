#!/usr/bin/env python3
"""
Simple test script for the Document QA API endpoints.
"""

import requests
import json
import time
from pathlib import Path

# API base URL
BASE_URL = "http://localhost:8000"

def test_health_check():
    """Test the health check endpoint."""
    print("Testing health check...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    return response.status_code == 200

def test_file_upload(file_path):
    """Test file upload endpoint."""
    print(f"\nTesting file upload: {file_path}")
    
    if not Path(file_path).exists():
        print(f"File not found: {file_path}")
        return None
    
    with open(file_path, 'rb') as f:
        files = {'file': f}
        response = requests.post(f"{BASE_URL}/upload", files=files)
    
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    
    if response.status_code == 200:
        return response.json()['file_id']
    return None

def test_ask_question(file_id, question):
    """Test ask question endpoint."""
    print(f"\nTesting question submission...")
    
    data = {
        "file_id": file_id,
        "question": question
    }
    
    response = requests.post(f"{BASE_URL}/ask", json=data)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    
    if response.status_code == 200:
        return response.json()['question_id']
    return None

def test_get_answer(question_id, max_retries=10):
    """Test get answer endpoint with polling."""
    print(f"\nTesting answer retrieval...")
    
    for i in range(max_retries):
        response = requests.get(f"{BASE_URL}/answer/{question_id}")
        print(f"Status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Response: {data}")
            
            if data['status'] == 'completed':
                print(f"Answer: {data['answer']}")
                return True
            elif data['status'] == 'error':
                print(f"Error: {data.get('error', 'Unknown error')}")
                return False
            else:
                print(f"Status: {data['status']}, waiting...")
                time.sleep(5)
        else:
            print(f"Error: {response.text}")
            return False
    
    print("Timeout waiting for answer")
    return False

def main():
    """Run all API tests."""
    print("Document QA API Test Suite")
    print("=" * 40)
    
    # Test health check
    if not test_health_check():
        print("Health check failed!")
        return
    
    # Test file upload (you need to provide a test DOCX file)
    test_file = "test_document.docx"  # Replace with actual test file
    file_id = test_file_upload(test_file)
    
    if not file_id:
        print("File upload failed!")
        return
    
    # Wait a bit for indexing
    print("\nWaiting for document indexing...")
    time.sleep(10)
    
    # Test question submission
    question = "Какая основная тема документа?"
    question_id = test_ask_question(file_id, question)
    
    if not question_id:
        print("Question submission failed!")
        return
    
    # Test answer retrieval
    if test_get_answer(question_id):
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Answer retrieval failed!")

if __name__ == "__main__":
    main()