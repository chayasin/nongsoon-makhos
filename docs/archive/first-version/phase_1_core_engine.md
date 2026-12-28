# Phase 1: Core Engine & Minimal Web App

> First version, kept as it was. Replaced by [engine](../../model/engine.md).

## Description
Establish the baseline logic and interface. Thai checkers (Makhos) has strict rules, such as forced jumping and flying kings.

## Sub-tasks
1. **Core Logic (`engine/makhos.py`)**
   - 8x8 Board representation (1D array of length 32 or 2D 8x8).
   - Move generator (calculating valid forward moves and forced jumps).
   - State transition function.
   - Game over conditions (no pieces left, no moves left).
2. **Backend API (`api/main.py`)**
   - FastAPI server.
   - Endpoints for `create_game`, `make_move`, `get_state`.
3. **Frontend App (`webapp/`)**
   - Vite based project.
   - HTML/CSS grid for 8x8 board.
   - JS logic to restrict illegal client-side selections before sending to API.
