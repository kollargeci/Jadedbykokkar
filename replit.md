# JADED - Deep Discovery AI Platform

## Overview

JADED is a sophisticated Hungarian AI-powered platform designed for advanced scientific research and bioinformatics applications. The system features a complete, authentic implementation of AlphaFold 3 protein structure prediction and AlphaGenome genomics analysis, integrated with comprehensive AI services for scientific discovery.

**Core Features:**
- Authentic AlphaFold 3 implementation with JAX/Haiku neural networks
- Complete AlphaGenome genomic sequence analysis and gene expression prediction  
- Deep Research system with 300+ source analysis and 20,000-word document generation
- Hungarian-language interface with beautiful glassmorphism design
- Multi-AI integration (Cerebras, Gemini, Claude, OpenAI, Exa)
- 150+ scientific services across 6 major categories
- Real-time progress tracking with animated widgets

The platform is fully Hungarian ("teljes magyar") and provides professional-grade scientific tools without any simulated or demo functionality.

## User Preferences

- Application must be fully Hungarian language
- No simulated, demo, or fake functionality allowed
- Authentic implementations only
- Professional scientific accuracy required
- Beautiful, responsive UI with glassmorphism design

## System Architecture

### Frontend Architecture
- **Technology Stack**: Pure HTML/CSS/JavaScript with no frontend framework dependencies
- **Design Pattern**: Single-page application with Progressive Web App capabilities
- **UI Framework**: Custom CSS with Inter font family and glassmorphism design elements
- **Responsive Design**: Mobile-first approach with viewport-fit=cover for full-screen experience
- **Performance Optimization**: Preconnected external resources, deferred script loading, and optimized CDN usage

### Backend Architecture
- **Core Language**: Python-based backend with extensive scientific computing capabilities
- **Async Architecture**: Built on asyncio for handling concurrent operations and API calls
- **Modular Design**: Function-based architecture with specialized modules for different scientific domains
- **Enterprise Integration**: Full Google Cloud Platform suite integration for scalable cloud operations
- **AI Processing**: Integrated support for multiple AI platforms including Cerebras Cloud SDK

### Data Storage Solutions
- **Local Storage**: SQLite database for lightweight local data persistence
- **Cloud Storage**: Google Cloud Storage integration for large-scale data management
- **Enterprise Database**: Google BigQuery integration for analytical workloads
- **Document Storage**: Google Firestore for real-time data synchronization
- **Caching Strategy**: LRU cache implementation with memory optimization and garbage collection

### Authentication and Authorization
- **Enterprise SSO**: Google OAuth2 service account integration
- **Secure Secrets**: Google Cloud Secret Manager for API key and credential management
- **Multi-level Access**: Role-based access control through GCP identity management

### Scientific Computing Integration
- **AlphaFold 3**: Complete integration of DeepMind's protein structure prediction system
- **Bioinformatics Pipeline**: Advanced data processing pipeline for genomic and proteomic analysis
- **Scientific Libraries**: Optional SciPy integration for advanced numerical computations
- **Parallel Processing**: Concurrent futures and multiprocessing for computational intensive tasks

## External Dependencies

### Cloud Services
- **Google Cloud Platform**: Complete enterprise suite including AI Platform, BigQuery, Cloud Storage, Firestore, Secret Manager, and Monitoring
- **Cerebras Cloud**: Advanced AI model inference and training capabilities

### CDN and External Resources
- **Font Awesome 6.5.1**: Icon library via Cloudflare CDN
- **Highlight.js 11.9.0**: Syntax highlighting with Atom One Dark theme
- **Marked.js**: Markdown parsing and rendering
- **Google Fonts**: Inter font family for typography

### Scientific Libraries
- **AlphaFold 3**: Licensed protein structure prediction models (CC BY-NC-SA 4.0)
- **SciPy**: Optional advanced scientific computing library
- **HTTPX**: Modern async HTTP client for API communications

### Development Tools
- **Logging**: Built-in Python logging framework
- **Testing**: Absl testing framework integration
- **Documentation**: Sphinx documentation builder support

### Database Technologies
- **SQLite**: Embedded database for local data storage
- **Google BigQuery**: Cloud-based analytical database
- **Google Firestore**: NoSQL document database for real-time applications

The platform is designed for high availability and scalability, leveraging cloud-native architecture patterns while maintaining the flexibility to operate in various deployment environments.