# Lab 06 — Building a Tool-Using AI Agent with Ollama

## Overview

Developed intelligent AI agents using Python, LangChain, and Ollama, focusing on tool integration, memory management, RAG, Google Calendar, and workflow automation using n8n.

## Part A — Calculator Agent & Multiple Tools

Built a LangChain AI Agent powered by `llama3.2:3b` through Ollama.

**Integrated Tools:**
- Calculator for mathematical operations.
- Date and Time retrieval.
- Notepad for opening and writing text.
- File Search and File Creation.
- System Information retrieval.

## Part B — Memory-Enabled AI Agent

Enhanced the agent with short-term conversational memory and long-term memory using SQLite.

**Key Features:**
- Maintains conversation context.
- Stores user information using SQLite.
- Retrieves previously stored information through a Memory Search Tool.
- Integrates calculator functionality.

## Part C — RAG-Powered AI Agent

Integrated RAG with the university knowledge base using `data\handbook.pdf`.

**Key Features:**
- Retrieves university-related information.
- Answers programme and course questions.
- Combines RAG Search, Memory Search, and Calculator tools.

## Part D — Google Calendar Integration

Integrated Google Calendar using Google Cloud and OAuth authentication.

**Key Features:**
- Retrieves calendar events.
- Checks daily schedules.
- Creates new calendar events through AI Agent tools.

## Part E — n8n & Intelligent University Assistant

Set up n8n locally using Docker Desktop and connected it with Ollama to build AI-powered automation workflows.

**Workflow Components:**
- Chat Trigger and AI Agent.
- Ollama Chat Model.
- Simple Memory.
- Google Calendar integration.
- RAG and Vector Store.
- Google Sheets, Google Docs, and Gmail integrations.

**Main Capabilities:**
- University information retrieval.
- Calendar event checking and scheduling with approval.
- Student record management.
- Document generation.
- Automated email notifications.

## Technologies & Tools

- Python and LangChain
- Ollama (`llama3.2:3b`)
- SQLite
- RAG
- Google Calendar API
- Google Sheets, Docs, and Gmail
- n8n
- Docker Desktop
- Google OAuth

## Learning Outcomes

- Developed tool-using AI agents.
- Implemented conversational and persistent memory.
- Integrated RAG for knowledge retrieval.
- Connected AI agents with external APIs.
- Built automated workflows using n8n.
- Explored AI-powered university administration systems.

## Conclusion

This lab provided practical experience in building intelligent AI agents by combining LLMs, multiple tools, memory, RAG, Google Workspace integrations, and workflow automation. The final exercise focused on developing an Intelligent University Assistant to automate university-related tasks.</WritingBlock}


