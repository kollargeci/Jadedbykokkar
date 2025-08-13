# Download Instructions for VPS Deployment

## Files to Download from This Replit

Copy these files to your VPS at `/opt/jaded-platform/`:

### 1. Core Application Files
- `coordinator.py` (Main Python application - 1,761 lines)
- `index.html` (Frontend interface)
- `requirements.txt` (Python dependencies)

### 2. Production Configuration
- `docker-compose-production.yml` (Multi-service deployment)
- `Dockerfile.production` (Container build configuration)
- `VPS_DEPLOYMENT_GUIDE.md` (Complete deployment guide)

### 3. Credentials (if available)
- `gcp_service_account.json` (Google Cloud credentials)

### 4. Optional Service Directories
- `services/` folder (Multi-language microservices)

## Quick Download Commands for VPS

Once connected to your VPS (217.154.3.15):

```bash
# Create directory
mkdir -p /opt/jaded-platform
cd /opt/jaded-platform

# Option 1: If you have the files locally, use SCP
# scp coordinator.py root@217.154.3.15:/opt/jaded-platform/
# scp index.html root@217.154.3.15:/opt/jaded-platform/
# scp requirements.txt root@217.154.3.15:/opt/jaded-platform/

# Option 2: Create files directly on VPS
# Copy content from this Replit and paste into VPS files

# Option 3: Use wget if files are hosted somewhere
# wget https://your-host.com/coordinator.py
# wget https://your-host.com/index.html
```

## File Sizes for Verification

- `coordinator.py`: ~95KB (1,761 lines)
- `index.html`: ~75KB 
- `jaded.txt`: 334KB (complete source code archive)
- `VPS_DEPLOYMENT_GUIDE.md`: ~8KB

## After Download

1. Follow the `VPS_DEPLOYMENT_GUIDE.md` step by step
2. Install dependencies with Python virtual environment
3. Configure environment variables with your API keys
4. Start the systemd service
5. Configure Nginx reverse proxy
6. Access at http://217.154.3.15

## API Keys Needed

Add these to your `.env` file on the VPS:

```
CEREBRAS_API_KEY=your_key_here
OPENAI_API_KEY=your_key_here
ANTHROPIC_API_KEY=your_key_here
EXA_API_KEY=your_key_here
NASA_API_KEY=your_key_here
```

## Production Features Available

- AlphaFold 3 protein structure prediction with BioPython
- AlphaGenome genomic analysis with real bioinformatics
- Molecular docking with Lipinski's Rule compliance
- NASA API integration for space science data
- Multi-AI chat interface (Cerebras, OpenAI, Anthropic)
- Deep search with Exa API
- 100% authentic computational implementations

Your JADED platform will be production-ready on the VPS!