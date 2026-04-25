const API_URL = 'http://127.0.0.1:8000'; // Will update if port changes

// Game State
let board = [];
let currentPlayer = 1;
let legalMoves = [];
let isGameOver = false;

// UI State
let selectedSquare = null;
let currentPath = []; // For multi-jumps

document.addEventListener('DOMContentLoaded', () => {
    initGame();
    document.getElementById('reset-btn').addEventListener('click', resetGame);
});

async function request(endpoint, method = 'GET', body = null) {
    const url = `http://localhost:8000${endpoint}`;
    const options = {
        method,
        headers: { 'Content-Type': 'application/json' },
    };
    if (body) {
        options.body = JSON.stringify(body);
    }
    
    try {
        const res = await fetch(url, options);
        if (!res.ok) throw new Error("API Error");
        return await res.json();
    } catch (e) {
        console.error(e);
        alert("Failed to connect to backend. Make sure the FastAPI server is running on port 8000.");
        return null;
    }
}

function renderBoard() {
    const boardEl = document.getElementById('board');
    boardEl.innerHTML = '';
    
    for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
            const square = document.createElement('div');
            const isDark = (r + c) % 2 === 1;
            square.className = `square ${isDark ? 'dark' : 'light'}`;
            square.dataset.r = r;
            square.dataset.c = c;
            
            // Render piece
            const pieceVal = board[r] ? board[r][c] : 0;
            if (pieceVal !== 0) {
                const piece = document.createElement('div');
                piece.className = 'piece';
                if (pieceVal === 1 || pieceVal === 2) piece.classList.add('p1');
                if (pieceVal === -1 || pieceVal === -2) piece.classList.add('p2');
                if (Math.abs(pieceVal) === 2) piece.classList.add('king');
                
                // If it's my turn and my piece is part of a legal move, make interactive
                if (currentPlayer === 1 && pieceVal > 0 && !isGameOver) {
                    const hasMove = legalMoves.some(m => m[0][0] === r && m[0][1] === c);
                    if (hasMove) {
                        piece.classList.add('interactive');
                    }
                }
                square.appendChild(piece);
            }
            
            // Highlight logic
            if (selectedSquare && selectedSquare.r === r && selectedSquare.c === c) {
                square.classList.add('selected');
            }
            
            // Path tracking highlight
            if (currentPath.some(p => p[0] === r && p[1] === c)) {
                square.classList.add('selected');
            }
            
            // Possible jump/move targets
            let nextStepValid = false;
            if (selectedSquare) {
                nextStepValid = getValidNextSteps(r, c);
                if (nextStepValid) {
                    square.classList.add('hint');
                    square.addEventListener('click', () => handleSquareClick(r, c));
                }
            } 
            
            // Allow switching pieces if we haven't committed to a partial move yet
            if (!nextStepValid && pieceVal > 0 && currentPlayer === 1 && (!selectedSquare || currentPath.length === 1)) {
                square.addEventListener('click', () => {
                    selectedSquare = {r, c};
                    currentPath = [[r, c]];
                    renderBoard();
                });
            }
            
            boardEl.appendChild(square);
        }
    }
}

function getValidNextSteps(targetR, targetC) {
    // Looks at all legal sequences and filters ones matching currentPath
    const validMoves = legalMoves.filter(m => {
        // Must match history exactly
        for (let i = 0; i < currentPath.length; i++) {
            if (m[i][0] !== currentPath[i][0] || m[i][1] !== currentPath[i][1]) return false;
        }
        // Must have a next step at targetR, targetC
        return m.length > currentPath.length && m[currentPath.length][0] === targetR && m[currentPath.length][1] === targetC;
    });
    return validMoves.length > 0;
}

async function handleSquareClick(r, c) {
    if (!selectedSquare) return;
    
    currentPath.push([r, c]);
    
    // Check if this path completes a move
    const completedMove = legalMoves.find(m => m.length === currentPath.length && m.every((coord, i) => coord[0] === currentPath[i][0] && coord[1] === currentPath[i][1]));
    
    if (completedMove) {
        // Complete move, send to server
        const state = await request('/move', 'POST', { move: currentPath });
        selectedSquare = null;
        currentPath = [];
        updateState(state);
    } else {
        // Move is partial (e.g. multi-jump), wait for next clicks
        renderBoard();
    }
}


function updateState(state) {
    if (!state) return;
    board = state.board;
    currentPlayer = state.current_player;
    legalMoves = state.legal_moves;
    isGameOver = state.is_game_over;
    
    const turnEl = document.getElementById('turn-indicator');
    const winnerEl = document.getElementById('winner-text');
    
    if (isGameOver) {
        turnEl.classList.add('hidden');
        winnerEl.classList.remove('hidden');
        if (state.winner === 1) winnerEl.textContent = "You Win!";
        else if (state.winner === -1) winnerEl.textContent = "AI Wins!";
        else winnerEl.textContent = "It's a Draw!";
    } else {
        winnerEl.classList.add('hidden');
        turnEl.classList.remove('hidden');
        turnEl.textContent = currentPlayer === 1 ? "Your Turn (Red)" : "AI thinking (Blue)...";
        
        if (currentPlayer === -1) {
            // Fake AI for now (random move) Phase 1
            setTimeout(mockAIMove, 1000);
        }
    }
    
    renderBoard();
}

async function mockAIMove() {
    if (legalMoves.length === 0) return;
    
    const ai_style = document.getElementById('ai-style').value;
    const mcts_sims = parseInt(document.getElementById('mcts-sims').value) || 200;
    const mcts_temp = parseFloat(document.getElementById('mcts-temp').value) || 0.0;
    const mcts_cpuct = parseFloat(document.getElementById('mcts-cpuct').value) || 1.5;
    
    const turnEl = document.getElementById('turn-indicator');
    
    // UI Feedback that the AI is mathematically thinking
    turnEl.textContent = `AI calculating via ${ai_style.replace('.pt', '')}...`;
    
    const state = await request('/ai-move', 'POST', { 
        model_name: ai_style,
        num_simulations: mcts_sims,
        temperature: mcts_temp,
        c_puct: mcts_cpuct
    });
    updateState(state);
}

async function fetchModels() {
    const models = await request('/models');
    if (!models) return;
    
    const select = document.getElementById('ai-style');
    select.innerHTML = ''; 
    models.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m;
        if (m === "Random") opt.textContent = "👶 Dummy Random AI";
        else opt.textContent = "🤖 Master Brain: " + m.replace('.pt', '');
        select.appendChild(opt);
    });
    
    // Always auto-select the absolute smartest/latest model
    if (models.length > 1) {
        select.value = models[models.length - 1]; 
    }
}

async function initGame() {
    await fetchModels();
    const state = await request('/state');
    updateState(state);
}

async function resetGame() {
    const state = await request('/reset');
    selectedSquare = null;
    currentPath = [];
    updateState(state);
}
