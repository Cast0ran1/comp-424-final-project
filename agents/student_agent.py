"""Student agent for Goblet Gobblers (COMP 424, Fall 2026).
 
Minimax with alpha-beta pruning (Lectures 6 and 7), iterative deepening, a line-based
evaluation function and simple move ordering. Before searching, a safety net plays an
immediate win and removes moves that let the opponent win at once.
All game rules come from the course's helpers.py. """


import time
import constants
from agents.agent import Agent
from store import register_agent
from helpers import (get_valid_moves, copy_state, execute_move, check_winner,
                     check_endgame, check_move_validity, top_view, LINES)
from constants import MAX_PLIES, OBSTACLE, LARGE

TIME_BUDGET = 1.7# seconds per move measured from the start of step()
MAX_DEPTH = 50 # iterative deepening stops at this depth

# turn this off only when we want to test normal minimax
USE_ALPHA_BETA = True # False = plain minimax (only for experiments at small depth)
# check the more promising moves first
USE_MOVE_ORDERING = True
# give extra value to lines that we could finish by covering a smaller piece
USE_COVER_FEATURE = True    

# a line becomes more valuable as we get more pieces into it
LINE_WEIGHTS = (0, 1, 4, 16)  # value of an open line holding 0, 1, 2 or 3 pieces of one side
COVER_WEIGHT = 8 # value of a line that one covering move could complete

USE_REPETITION_DRAW = True  # a position that already occurred in this game scores 0 (see minimax)
# use quicker checks to see if the game has ended
USE_FAST_TERMINAL_TEST = True 
 
# this is much bigger than our normal board score so winning always matters more
WIN_SCORE = 1000000    
 
 
@register_agent("student_agent")
class StudentAgent(Agent):
 
    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        # count how many times the game has asked our agent to move
        self.move_count = 0
        # count how many positions minimax checks during the search (for our experiments)
        self.nodes = 0
        # remember how deep the search got on the last move
        self.depth_reached = 0
        # save positions that already happened in this game so we can avoid repeating them
        # one agent plays the whole game so this set lasts for the whole game
        self.seen_positions = set()
 
    def step(self, board, reserves, player, opponent):
        # start the timer before doing any work, so everything below has to fit in the time budget we have
        start = time.perf_counter()
        self.deadline = start + TIME_BUDGET
        self.player = player
        self.opponent = opponent
        ply = 2 * self.move_count + player - 1
        self.move_count += 1
        self.nodes = 0
        self.depth_reached = 0
 
        # lines through the obstacle can never be completed so we ignore them
        owners, _ = top_view(board)
        self.lines = []
        for line in LINES[constants.WIN_LENGTH]:
            blocked = False
            for (r, c) in line:
                if owners[r, c] == OBSTACLE:
                    blocked = True
            if not blocked:
                self.lines.append(line)
 
        # save this position so minimax can notice if we come back to it later
        self.seen_positions.add((board.tobytes(), player))
 
        moves = get_valid_moves(board, reserves, player)
        # keep a legal move ready in case something goes wrong later
        fallback = moves[0]
 
        # 1. safety net: win right now if we can, otherwise keep only the moves that do not lose at once
        # we do this before searching so a shallow heuristic score can never pick a move that loses next turn
        winning_move, safe_moves, finished = self.find_safe_moves(board, reserves, moves, ply)
        if winning_move is not None:
            return winning_move
        if len(safe_moves) > 0:
            fallback = safe_moves[0]
        if finished and len(safe_moves) > 0:
            root_moves = safe_moves
        else:
            # every move loses at once so we search all of them to delay the loss
            root_moves = moves
 
        # 2. iterative deepening: search depth 1 then 2 then 3 and keep going until time runs out
        # we always have the answer of the last finished depth ready so running out of time is safe
        if USE_MOVE_ORDERING:
            root_moves = self.order_moves(board, root_moves, player)
        best_move = fallback
        if finished:
            for depth in range(1, MAX_DEPTH + 1):
                try:
                    move, value = self.search_root(board, reserves, root_moves, depth, ply)
                except TimeoutError:
                    # this depth did not finish so we keep the answer from the previous depth
                    break
                best_move = move
                self.depth_reached = depth
                # try the best move first next time because this helps alpha beta prune more
                root_moves.remove(move)
                root_moves.insert(0, move)
                # a forced win or loss was found so searching deeper cannot change it
                if abs(value) > WIN_SCORE - 1000:
                    break
                # the search already reaches the end of the game
                if ply + depth >= MAX_PLIES:
                    break
 
        # 3. make sure the move we are returning is actually legal (remember an illegal move is a strike)
        if not check_move_validity(board, reserves, player, best_move):
            best_move = fallback
            
        # save the position after our move because this is where the opponent starts
        after_board, _ = self.simulate_move(board, reserves, player, best_move)
        self.seen_positions.add((after_board.tobytes(), opponent))
        return best_move
 
    def simulate_move(self, board, reserves, player, move):
        # make copies so we do not accidentally change the real game board
        new_board, new_reserves = copy_state(board, reserves)
        execute_move(new_board, new_reserves, player, move)
        return new_board, new_reserves
    
    """Return (winning move or None, safe moves, finished).
        A move is safe if it does not reveal an opponent line and the opponent has no
        winning reply. `finished` is False if the deadline stopped the checks early; only
        moves whose replies were all checked are in the safe list. """
    
    def find_safe_moves(self, board, reserves, moves, ply):
        # collect moves that do not let the opponent win straight away
        safe_moves = []
        for move in moves:
            if time.perf_counter() > self.deadline - 0.2:
                return None, safe_moves, False
            new_board, new_reserves = self.simulate_move(board, reserves, self.player, move)
            # check_winner checks the opponent first, this is the uncovering rule
            winner = check_winner(new_board, self.player)
            if winner == self.player:
                return move, [], True
            # uncovering a piece can reveal a line for the opponent so this move is not safe
            if winner == self.opponent:
                continue
            # the game reaches its move limit so there is no reply to check
            if ply + 1 >= MAX_PLIES:
                safe_moves.append(move)
                continue
            # the move is safe only if no reply of the opponent wins at once
            opponent_can_win = False
            for reply in get_valid_moves(new_board, new_reserves, self.opponent):
                reply_board, _ = self.simulate_move(new_board, new_reserves, self.opponent, reply)
                if check_winner(reply_board, self.opponent) == self.opponent:
                    opponent_can_win = True
                    break
            if not opponent_can_win:
                safe_moves.append(move)
        return None, safe_moves, True

    """Search every root move to the given depth. Returns (best move, its value)"""
    def search_root(self, board, reserves, moves, depth, ply):

        # the root is our move (a max node). it is separate from minimax only because here
        # we need to remember which move gave the best value, not just the value
        best_move = moves[0]
        best_value = -2 * WIN_SCORE
        alpha = -2 * WIN_SCORE
        beta = 2 * WIN_SCORE
        for move in moves:
            new_board, new_reserves = self.simulate_move(board, reserves, self.player, move)
            value = self.minimax(new_board, new_reserves, depth - 1, alpha, beta,
                                 self.opponent, ply + 1)
            if value > best_value:
                best_value = value
                best_move = move
            if USE_ALPHA_BETA:
                alpha = max(alpha, best_value)
        return best_move, best_value

    """Value of the position for OUR agent; `to_move` plays next, `ply` plies were played
            alpha = the best value we (MAX) are already sure of on this path
            beta  = the best value the opponent (MIN) is already sure of on this path """
    def minimax(self, board, reserves, depth, alpha, beta, to_move, ply):
        
        # stop searching when we reach our time limit, step() catches this and keeps the last depth
        if time.perf_counter() > self.deadline:
            raise TimeoutError()
        self.nodes += 1
 
        # check if the game is over in the same order as the referee:
        # a line (the opponent is checked first because of the uncovering rule), then the ply cap
        if USE_FAST_TERMINAL_TEST:
            # this is faster than check_endgame because check_endgame lists every legal move
            # just to see if one exists, no legal move is checked below where we get the moves anyway
            winner = check_winner(board, 3 - to_move)
            if winner != 0:
                return self.win_value(winner, ply)
            # the game hit 100 plies so it is a draw
            if ply >= MAX_PLIES:
                return 0
        else:
            game_over, winner, _ = check_endgame(board, reserves, to_move, ply)
            if game_over:
                return self.win_value(winner, ply)
 
        # if we reach a position that already happened then we are just repeating ourselves
        # this is our own heuristic not a game rule: shuffling pieces back and forth ends in a draw
        # at the ply cap anyway, so scoring it 0 makes the agent look for a new plan when it is ahead
        if USE_REPETITION_DRAW and (board.tobytes(), to_move) in self.seen_positions:
            return 0
 
        # we have looked as far ahead as this search allows so estimate the board now
        if depth == 0:
            return self.evaluate(board)
 
        moves = get_valid_moves(board, reserves, to_move)
        next_player = 3 - to_move

        # if there are no legal moves let the official helper decide what happens (this is rare)
        if len(moves) == 0:
            game_over, winner, _ = check_endgame(board, reserves, to_move, ply)
            if game_over:
                return self.win_value(winner, ply)
            return self.minimax(board, reserves, depth - 1, alpha, beta, next_player, ply + 1)
        if USE_MOVE_ORDERING:
            moves = self.order_moves(board, moves, to_move)
 
        if to_move == self.player:
            # it is our turn so we want the highest score possible (max node)
            best_value = -2 * WIN_SCORE
            for move in moves:
                new_board, new_reserves = self.simulate_move(board, reserves, to_move, move)
                value = self.minimax(new_board, new_reserves, depth - 1, alpha, beta,
                                     next_player, ply + 1)
                best_value = max(best_value, value)
                if USE_ALPHA_BETA:
                    alpha = max(alpha, best_value)
                    # the opponent already has a better option somewhere else so we can stop here
                    if alpha >= beta:
                        break
            return best_value
        else:
            # it is the opponent's turn so they will choose the lowest score for us (min node)
            best_value = 2 * WIN_SCORE
            for move in moves:
                new_board, new_reserves = self.simulate_move(board, reserves, to_move, move)
                value = self.minimax(new_board, new_reserves, depth - 1, alpha, beta,
                                     next_player, ply + 1)
                best_value = min(best_value, value)
                if USE_ALPHA_BETA:
                    beta = min(beta, best_value)
                    # we already have a better option somewhere else so we can stop here
                    if alpha >= beta:
                        break
            return best_value
        
    """Value of a finished game: earlier wins and later losses score higher; 0 = draw"""
    def win_value(self, winner, ply):
        # subtracting the ply makes the agent prefer the fastest win and the slowest loss
        if winner == self.player:
            return WIN_SCORE - ply
        if winner == self.opponent:
            return -WIN_SCORE + ply
        return 0


    """Heuristic value of a non-terminal position from our agent's point of view.
        For every line without the obstacle, an open line (pieces of one side only) is
        worth LINE_WEIGHTS[count] to that side.

        Cover feature: a line where a side has WIN_LENGTH - 1 pieces and the last cell holds
        an opponent Small or Medium could be completed by covering that piece - so it is worth
        COVER_WEIGHT to that side """
    
    def evaluate(self, board):
        
        # get the visible owner and size of every cell because only top pieces count
        owners, sizes = top_view(board)
        need = constants.WIN_LENGTH - 1
        # positive scores are good for us and negative scores are good for the opponent
        score = 0
        for line in self.lines:
            mine = 0
            theirs = 0
            my_size = -1       
            their_size = -1
            for (r, c) in line:
                if owners[r, c] == self.player:
                    mine += 1
                    my_size = sizes[r, c]
                elif owners[r, c] == self.opponent:
                    theirs += 1
                    their_size = sizes[r, c]

            # if the opponent has no pieces in this line then it is open for us
            # the weights grow fast (1, 4, 16) because each extra piece brings us much closer to a win
            if theirs == 0:
                score += LINE_WEIGHTS[mine]
            # if we have no pieces in this line then it is open for the opponent
            elif mine == 0:
                score -= LINE_WEIGHTS[theirs]

            # check if we could finish a line by covering a smaller opponent piece
            # a large piece cannot be covered so it does not count
            elif USE_COVER_FEATURE:
                if mine == need and theirs == 1 and their_size < LARGE:
                    score += COVER_WEIGHT
                if theirs == need and mine == 1 and my_size < LARGE:
                    score -= COVER_WEIGHT
        return score

    """Return the moves sorted so the most promising are searched first (Lecture 7).
            Priority: completes a line of the mover (+100), lands in a line where the other
            side has WIN_LENGTH - 1 pieces (+50), covers an opponent piece (+10). No move is removed """
    
    def order_moves(self, board, moves, to_move):
        # ordering only changes how fast alpha beta prunes, it never changes the minimax value
        owners, _ = top_view(board)
        # work out which player is not making this move
        other = 3 - to_move
        need = constants.WIN_LENGTH - 1
        # cells where the current player could complete a winning line
        win_cells = []
        # cells that could block a line where the opponent is one piece away from winning
        block_cells = []
        for line in self.lines:
            mine = 0
            theirs = 0
            for (r, c) in line:
                if owners[r, c] == to_move:
                    mine += 1
                elif owners[r, c] == other:
                    theirs += 1
            for cell in line:
                if mine == need and owners[cell] != to_move:
                    win_cells.append(cell)
                if theirs == need:
                    block_cells.append(cell)
 
        # store each move with its priority score so we can sort them
        scored = []
        for move in moves:
            priority = 0
            if move.dest in win_cells:
                priority += 100
            if move.dest in block_cells:
                priority += 50
            if owners[move.dest] == other:
                priority += 10
            scored.append((priority, move))
            
        # put the highest priority moves first, ties keep their original order
        scored.sort(key=lambda pair: pair[0], reverse=True)
        ordered = []
        for priority, move in scored:
            ordered.append(move)
        return ordered
 