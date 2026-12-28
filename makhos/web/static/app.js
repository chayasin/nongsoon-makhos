// The local web page: board, moves and the choice of styles, on top of the API of makhos/web/server.py.
// Game State
let board = [];
let currentPlayer = 1;
let legalMoves = [];
let isGameOver = false;
let lastMove = [];

// UI State
let selectedSquare = null;
let currentPath = []; // For multi-jumps
let aiTimer = null;
let turn = 0; // Goes up with every new state, so an answer to an older question can be recognised

const RETRY_MS = 1500;

document.addEventListener('DOMContentLoaded', () => {
    initGame();
    document.getElementById('reset-btn').addEventListener('click', resetGame);
    document.getElementById('play-style').addEventListener('change', showStyle);
});

class RequestError extends Error {
    constructor(status, message) {
        super(message);
        this.status = status; // 0 if the server could not be reached
    }
}

async function request(endpoint, method = 'GET', body = null) {
    const options = { method };
    if (body) {
        options.headers = { 'Content-Type': 'application/json' };
        options.body = JSON.stringify(body);
    }
    let res, data;
    try {
        res = await fetch(endpoint, options);
        data = await res.json();
    } catch (e) {
        throw new RequestError(0, 'Cannot reach the server.');
    }
    if (!res.ok) throw new RequestError(res.status, data.detail || 'Something went wrong.');
    return data;
}

function showMessage(text) {
    const el = document.getElementById('turn-indicator');
    el.className = '';
    el.textContent = text;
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
            
            if (lastMove.some(p => p[0] === r && p[1] === c)) {
                square.classList.add('last-move');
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
    
    if (!completedMove) {
        // Move is partial (e.g. multi-jump), wait for next clicks
        renderBoard();
        return;
    }
    const move = currentPath;
    selectedSquare = null;
    currentPath = [];
    legalMoves = []; // no second move while this one is on its way
    renderBoard();
    const asked = turn;
    try {
        const state = await request('move', 'POST', { move });
        if (asked === turn) updateState(state);
    } catch (e) {
        if (asked === turn) recover(e);
    }
}

function updateState(state) {
    clearTimeout(aiTimer);
    turn++;
    board = state.board;
    currentPlayer = state.current_player;
    legalMoves = state.legal_moves;
    isGameOver = state.is_game_over;
    lastMove = state.last_move || [];
    selectedSquare = null;
    currentPath = [];
    
    if (isGameOver) {
        showMessage(state.winner === 1 ? 'You win!' : state.winner === -1 ? 'The AI wins!' : "It's a draw!");
        document.getElementById('turn-indicator').className = 'game-over';
    } else if (currentPlayer === 1) {
        showMessage('Your turn (red)');
    } else {
        showMessage('The AI is thinking...');
        aiTimer = setTimeout(askAI, 500);
    }
    renderBoard();
}

// Something failed: say so, then continue from what the server knows
function recover(error, message = error.message) {
    showMessage(message);
    clearTimeout(aiTimer);
    aiTimer = setTimeout(loadState, RETRY_MS);
}

async function loadState() {
    const asked = turn;
    try {
        const state = await request('state');
        if (asked !== turn) return;
        if (lastMove.length && !state.last_move) {
            // Idle for too long, or the server restarted
            document.getElementById('ai-comment').textContent = 'Your earlier game has ended, so this is a new one.';
        }
        updateState(state);
    } catch (e) {
        if (asked === turn) recover(e, `${e.message} Trying again...`);
    }
}

function numberFrom(id, fallback) {
    const el = document.getElementById(id);
    const value = parseFloat(el.value);
    return Number.isNaN(value) ? fallback : Math.min(Math.max(value, Number(el.min)), Number(el.max));
}

async function askAI() {
    const asked = turn;
    const playStyle = document.getElementById('play-style').value;
    const body = {
        player: -1,
        model_name: document.getElementById('ai-style').value || 'Random',
        num_simulations: Math.round(numberFrom('mcts-sims', 200)),
        temperature: numberFrom('mcts-temp', 0),
        c_puct: numberFrom('mcts-cpuct', 1.5)
    };
    if (playStyle) {
        body.style = playStyle;
        body.nodes = parseInt(document.getElementById('difficulty').value);
    }
    try {
        const state = await request('ai-move', 'POST', body);
        if (asked !== turn) return;
        document.getElementById('ai-comment').textContent = describeMove(state.ai);
        updateState(state);
    } catch (e) {
        if (asked === turn) recover(e);
    }
}

const plural = (n, word) => `${n} ${n === 1 ? word : word === 'man' ? 'men' : word + 's'}`;

// One line about what the AI just did, or nothing for an ordinary move
function describeMove(ai) {
    if (!ai) return '';
    const special = {
        umbrella: 'ทิ้งร่ม! ☂️ The AI lets you have a king, and then takes it.',
        shot: 'A shot! The AI gives one to take more.',
        sen: 'เซ่น! The AI gives a piece and takes nothing back.',
        steering: 'The AI is preparing something...',
        trap: 'The AI sets a trap. Careful!',
        tempting: 'The AI gives you a chance.',
    }[ai.reason];
    if (special) return special;
    const list = (men, kings) => [men && plural(men, 'man'), kings && plural(kings, 'king')].filter(Boolean).join(' and ');
    if (ai.sacrifice) {
        const { men_given, kings_given, men_won, kings_won, wins } = ai.sacrifice;
        const won = list(men_won, kings_won);
        const text = `Sacrifice! The AI offers ${list(men_given, kings_given)}`;
        if (wins) return `${text} to win the game.`;
        return won ? `${text} for ${won}.` : `${text}.`;
    }
    if (ai.reason === 'unusual') return 'The AI tries something unusual.';
    return '';
}

async function fetchStyles() {
    const styles = await request('styles');
    const select = document.getElementById('play-style');
    select.innerHTML = '';
    styles.forEach(s => {
        const opt = document.createElement('option');
        opt.value = s.name;
        opt.textContent = s.name[0].toUpperCase() + s.name.slice(1);
        opt.dataset.description = s.description;
        select.appendChild(opt);
    });
    const network = document.createElement('option');
    network.value = '';
    network.textContent = 'Neural network only';
    network.dataset.description = 'The trained network with its own search. Weaker than the styles.';
    select.appendChild(network);
    showStyle();
}

function showStyle() {
    const select = document.getElementById('play-style');
    const opt = select.selectedOptions[0];
    document.getElementById('style-description').textContent = opt ? opt.dataset.description : '';
    document.getElementById('style-controls').classList.toggle('hidden', !select.value);
    document.getElementById('network-controls').classList.toggle('hidden', !!select.value);
}

async function fetchModels() {
    const models = await request('models');
    const select = document.getElementById('ai-style');
    select.innerHTML = ''; 
    models.forEach(m => {
        const opt = document.createElement('option');
        opt.value = m;
        opt.textContent = m === 'Random' ? 'Random moves' : m.replace('.pt', '');
        select.appendChild(opt);
    });
    
    // Always auto-select the absolute smartest/latest model
    if (models.length > 1) {
        select.value = models[models.length - 1]; 
    }
}

async function initGame() {
    try {
        await fetchModels();
        await fetchStyles();
    } catch (e) {
        showMessage(`${e.message} Trying again...`);
        setTimeout(initGame, RETRY_MS);
        return;
    }
    await loadState();
}

async function resetGame() {
    clearTimeout(aiTimer);
    const asked = ++turn; // forget any answer still on its way
    document.getElementById('ai-comment').textContent = '';
    try {
        const state = await request('reset', 'POST');
        if (asked === turn) updateState(state);
    } catch (e) {
        if (asked === turn) recover(e);
    }
}
