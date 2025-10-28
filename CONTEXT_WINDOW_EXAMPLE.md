# Context Window Implementation - How It Works

## Overview
The context window feature allows the API to maintain conversation history, enabling the LLM to remember previous interactions and provide contextually relevant responses.

## How It Works

### 1. **First Request (No Context)**
When starting a new conversation, send only the user query:

```json
POST /api/gemini
{
  "user_query": "What is Python?"
}
```

Response:
```json
{
  "content": "Python is a high-level programming language...",
  "role": "assistant"
}
```

### 2. **Subsequent Requests (With Context)**
To maintain conversation history, include previous messages in the `context_window`:

```json
POST /api/gemini
{
  "user_query": "What are its main features?",
  "context_window": [
    {
      "role": "user",
      "content": "What is Python?"
    },
    {
      "role": "assistant",
      "content": "Python is a high-level programming language..."
    }
  ]
}
```

The LLM now understands that "its" refers to Python from the previous conversation.

### 3. **Continuing the Conversation**
Keep building the context by appending new messages:

```json
POST /api/gemini
{
  "user_query": "Can you show me an example?",
  "context_window": [
    {
      "role": "user",
      "content": "What is Python?"
    },
    {
      "role": "assistant",
      "content": "Python is a high-level programming language..."
    },
    {
      "role": "user",
      "content": "What are its main features?"
    },
    {
      "role": "assistant",
      "content": "Python's main features include easy syntax, dynamic typing..."
    }
  ],
  "max_context_messages": 10
}
```

## Key Features

### Context Window Limiting
- **Default Limit**: 10 messages (5 exchanges)
- **Customizable**: Set `max_context_messages` to control memory
- **Auto-trimming**: Only keeps the most recent N messages to prevent token overflow

### Why Limit Context?
1. **Token Limits**: APIs have maximum token limits
2. **Cost Optimization**: Fewer tokens = lower costs
3. **Performance**: Faster response times with smaller context
4. **Relevance**: Recent messages are usually more relevant

## Implementation Details

### Backend Flow:
1. **System Message**: Always starts with "You are a helpful assistant"
2. **Context Window**: Adds up to N previous messages (if provided)
3. **Current Query**: Appends the new user query
4. **API Call**: Sends all messages to Gemini
5. **Response**: Returns the assistant's reply

### Message Structure:
```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Previous question"},
    {"role": "assistant", "content": "Previous answer"},
    {"role": "user", "content": "Current question"}
]
```

## Client-Side Implementation Example

```python
import requests

class ChatClient:
    def __init__(self, api_url="http://localhost:8881/api/gemini"):
        self.api_url = api_url
        self.context_window = []
    
    def send_message(self, user_query: str):
        # Prepare request
        payload = {
            "user_query": user_query,
            "context_window": self.context_window,
            "max_context_messages": 10
        }
        
        # Call API
        response = requests.post(self.api_url, json=payload)
        assistant_response = response.json()
        
        # Update context window
        self.context_window.append({
            "role": "user",
            "content": user_query
        })
        self.context_window.append({
            "role": "assistant",
            "content": assistant_response["content"]
        })
        
        return assistant_response["content"]
    
    def clear_context(self):
        """Clear conversation history"""
        self.context_window = []

# Usage
client = ChatClient()
response1 = client.send_message("What is FastAPI?")
print(response1)

response2 = client.send_message("How do I install it?")  # Knows "it" = FastAPI
print(response2)

response3 = client.send_message("Show me an example")  # Continues the conversation
print(response3)

# Start fresh conversation
client.clear_context()
```

## cURL Examples

### First message:
```bash
curl -X POST http://localhost:8881/api/gemini \
  -H "Content-Type: application/json" \
  -d '{
    "user_query": "What is machine learning?"
  }'
```

### Follow-up with context:
```bash
curl -X POST http://localhost:8881/api/gemini \
  -H "Content-Type: application/json" \
  -d '{
    "user_query": "What are its applications?",
    "context_window": [
      {"role": "user", "content": "What is machine learning?"},
      {"role": "assistant", "content": "Machine learning is a subset of AI..."}
    ]
  }'
```

## Best Practices

1. **Store Context Client-Side**: Keep conversation history in your frontend/client
2. **Limit Context Size**: Use `max_context_messages` to prevent token overflow
3. **Clear Context**: Provide a way to start fresh conversations
4. **Error Handling**: Handle cases where context becomes too large
5. **Session Management**: Associate context with user sessions in production

## Benefits

✅ **Contextual Responses**: LLM remembers previous conversation
✅ **Natural Dialogue**: Users can ask follow-up questions naturally
✅ **Efficient**: Only sends recent relevant messages
✅ **Flexible**: Adjustable context window size
✅ **Stateless API**: Context managed by client, not server

