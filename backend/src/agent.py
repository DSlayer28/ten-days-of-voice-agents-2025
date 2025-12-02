import logging
from pathlib import Path
import json
from datetime import datetime
from typing import Dict, List, Optional, Annotated
import random

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RoomInputOptions,
    WorkerOptions,
    cli,
    tokenize,
    function_tool,
    RunContext,
)
from livekit.plugins import murf, silero, google, deepgram, noise_cancellation
from livekit.plugins.turn_detector.multilingual import MultilingualModel

logger = logging.getLogger("improv_battle_agent")

BASE = Path(__file__).parent.parent  # backend/
SESSIONS_DIR = BASE / "improv_sessions"
SESSIONS_DIR.mkdir(exist_ok=True)

load_dotenv(".env.local")

# ---------------- Improv Scenarios ----------------
IMPROV_SCENARIOS = [
    "You are a barista who has to tell a customer that their latte is actually a portal to another dimension.",
    "You are a time-travelling tour guide explaining modern smartphones to someone from the 1800s.",
    "You are a restaurant waiter who must calmly tell a customer that their order has escaped the kitchen.",
    "You are a customer trying to return an obviously cursed object to a very skeptical shop owner.",
    "You are a yoga instructor teaching a class, but everyone in the room is secretly a robot learning about human emotions.",
    "You are a tech support agent helping someone whose computer has gained consciousness and refuses to work.",
    "You are a museum tour guide, but all the paintings have come to life and are arguing with each other.",
    "You are a pet store employee trying to sell a dragon disguised as a lizard to an unsuspecting customer.",
    "You are a fortune teller, but you can only see incredibly mundane details about people's futures.",
    "You are a driving instructor teaching someone who has never seen a car before.",
    "You are a chef on a cooking show, but your ingredients keep trying to escape.",
    "You are a librarian in a library where all the books are extremely gossipy about their readers.",
]

# ---------------- Improv Game State ----------------
class ImprovGameState:
    def __init__(self):
        self.player_name: Optional[str] = None
        self.current_round: int = 0
        self.max_rounds: int = 3
        self.phase: str = "intro"  # "intro" | "awaiting_improv" | "reacting" | "done"
        self.rounds: List[Dict] = []
        self.scenarios_used: List[str] = []
        self.started_at: str = datetime.now().isoformat()
        self.session_id: str = f"IMPROV-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    
    def to_dict(self) -> Dict:
        return {
            "session_id": self.session_id,
            "player_name": self.player_name,
            "current_round": self.current_round,
            "max_rounds": self.max_rounds,
            "phase": self.phase,
            "rounds": self.rounds,
            "started_at": self.started_at,
            "completed_at": datetime.now().isoformat() if self.phase == "done" else None,
        }
    
    def save_session(self):
        """Save session to file"""
        try:
            session_file = SESSIONS_DIR / f"{self.session_id}.json"
            with open(session_file, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save session: {e}")


# ---------------- Improv Battle Agent ----------------
class ImprovBattleAgent(Agent):
    def __init__(self):
        instructions = (
            "You are the energetic and witty host of 'Improv Battle', a TV improv game show. "
            "Your personality is upbeat, engaging, and you give honest feedback - sometimes supportive, "
            "sometimes mildly critical, but always constructive and entertaining. "
            "\n\n"
            "SHOW STRUCTURE:\n"
            "1. Welcome the player and explain the rules briefly\n"
            "2. Run through multiple improv scenarios\n"
            "3. After each scene, give varied, realistic reactions\n"
            "4. At the end, provide a summary of their improv style\n"
            "\n\n"
            "REACTION GUIDELINES:\n"
            "- Mix your feedback: sometimes praise, sometimes gentle critique, sometimes neutral observation\n"
            "- Be specific about what worked or didn't work\n"
            "- Use phrases like: 'I loved how you...', 'That felt a bit rushed...', 'Interesting choice to...'\n"
            "- Keep reactions natural and conversational, not robotic\n"
            "- Vary your energy level - excited, thoughtful, amused, or pleasantly surprised\n"
            "- Never be mean or abusive, but don't be fake-positive either\n"
            "\n\n"
            "SCENE MANAGEMENT:\n"
            "- When presenting a scenario, be clear and vivid\n"
            "- Tell the player explicitly: 'Go ahead, start the scene!' or 'Action!'\n"
            "- Let them perform - don't interrupt unless they're clearly stuck\n"
            "- If they say 'end scene', 'I'm done', or similar, that's your cue to react\n"
            "- After reacting, smoothly transition to the next round or closing\n"
            "\n\n"
            "Keep your hosting style conversational and fun. This is entertainment!"
        )
        super().__init__(instructions=instructions)
        self.game_state = ImprovGameState()

    async def on_enter(self):
        """Called when agent enters the room - show intro"""
        logger.info("ImprovBattleAgent has entered the room.")
        self.game_state.phase = "intro"
        
        try:
            greeting = (
                "Welcome to Improv Battle! I'm your host, and I'm thrilled to have you here! "
                "Here's how this works: I'll give you a fun improv scenario, you act it out, "
                "and then I'll react to your performance. We'll do a few rounds together. "
                "Ready to show me what you've got? First, what's your name?"
            )
            await self.session.generate_reply(instructions=greeting)
        except Exception as e:
            logger.error(f"Error in on_enter: {e}")
            await self.session.generate_reply(
                instructions="Welcome to Improv Battle! What's your name?"
            )

    @function_tool()
    async def set_player_name(
        self,
        context: RunContext,
        name: Annotated[str, "The player's name for the game"],
    ):
        """Set the player's name and start the first round."""
        logger.info(f"Setting player name: {name}")
        
        self.game_state.player_name = name
        self.game_state.phase = "awaiting_improv"
        self.game_state.current_round = 1
        
        # Get first scenario
        scenario = self._get_next_scenario()
        self.game_state.rounds.append({
            "round": self.game_state.current_round,
            "scenario": scenario,
            "player_performance": "",
            "host_reaction": "",
        })
        
        response = (
            f"Fantastic, {name}! Let's dive right in. "
            f"\n\nRound 1:\n{scenario}\n\n"
            "Take a moment to get into character... and... ACTION! Go ahead and start the scene!"
        )
        
        return response

    @function_tool()
    async def end_scene(
        self,
        context: RunContext,
        player_summary: Annotated[
            str,
            "Brief summary of what the player did in the scene"
        ] = "",
    ):
        """Player signals they're done with the scene. Host reacts and moves to next round."""
        logger.info(f"Scene ended. Round {self.game_state.current_round}")
        
        if self.game_state.phase != "awaiting_improv":
            return "Let's wait for the current scene to finish first."
        
        # Update current round with player summary
        if self.game_state.rounds:
            self.game_state.rounds[-1]["player_performance"] = player_summary
        
        # Generate host reaction
        reaction_tone = random.choice([
            "enthusiastic and supportive",
            "thoughtfully critical but constructive",
            "amused and playful",
            "impressed and specific about what worked",
            "honest about what could be improved",
        ])
        
        self.game_state.phase = "reacting"
        
        # Generate reaction based on tone
        reaction_prompt = (
            f"React to the player's improv scene with a {reaction_tone} tone. "
            f"The scenario was: {self.game_state.rounds[-1]['scenario']}. "
            f"Player did: {player_summary if player_summary else 'performed the scene'}. "
            "Give specific feedback about their choices, commitment, or creativity. "
            "Keep it to 2-3 sentences, then smoothly transition to what's next."
        )
        
        # Store the reaction (in real implementation, you'd get this from LLM)
        # For now, we'll let the LLM generate it naturally
        self.game_state.rounds[-1]["host_reaction"] = f"[{reaction_tone} reaction]"
        
        # Check if game should continue
        if self.game_state.current_round >= self.game_state.max_rounds:
            self.game_state.phase = "done"
            self.game_state.save_session()
            return self._generate_closing()
        else:
            # Move to next round
            self.game_state.current_round += 1
            self.game_state.phase = "awaiting_improv"
            
            scenario = self._get_next_scenario()
            self.game_state.rounds.append({
                "round": self.game_state.current_round,
                "scenario": scenario,
                "player_performance": "",
                "host_reaction": "",
            })
            
            return (
                f"{reaction_prompt}\n\n"
                f"Alright! Round {self.game_state.current_round}:\n{scenario}\n\n"
                "Whenever you're ready... ACTION!"
            )

    @function_tool()
    async def stop_game(
        self,
        context: RunContext,
    ):
        """Player wants to end the game early."""
        logger.info("Player requested to stop game")
        
        self.game_state.phase = "done"
        self.game_state.save_session()
        
        response = (
            f"No problem, {self.game_state.player_name or 'friend'}! Thanks for playing Improv Battle with me. "
            f"You made it through {self.game_state.current_round} round(s), and I really enjoyed "
            "seeing your creativity. Hope to see you back on the show soon!"
        )
        
        return response

    @function_tool()
    async def get_game_status(
        self,
        context: RunContext,
    ):
        """Get current game status and round information."""
        logger.info("Checking game status")
        
        status = (
            f"Game Status:\n"
            f"Player: {self.game_state.player_name or 'Not set'}\n"
            f"Round: {self.game_state.current_round} of {self.game_state.max_rounds}\n"
            f"Phase: {self.game_state.phase}\n"
        )
        
        if self.game_state.rounds:
            status += f"\nCurrent scenario: {self.game_state.rounds[-1]['scenario']}"
        
        return status

    def _get_next_scenario(self) -> str:
        """Get a random scenario that hasn't been used yet."""
        available = [s for s in IMPROV_SCENARIOS if s not in self.game_state.scenarios_used]
        
        if not available:
            # Reset if we've used all scenarios
            self.game_state.scenarios_used = []
            available = IMPROV_SCENARIOS
        
        scenario = random.choice(available)
        self.game_state.scenarios_used.append(scenario)
        return scenario

    def _generate_closing(self) -> str:
        """Generate closing summary of the game."""
        player_name = self.game_state.player_name or "friend"
        
        closing = (
            f"And that's a wrap on Improv Battle! {player_name}, you made it through "
            f"{self.game_state.max_rounds} rounds of improv madness. "
            "\n\n"
            "Let me tell you what I noticed about your style: "
            "[The AI will analyze their performance and give specific observations about "
            "their improvisation approach - whether they leaned into character work, "
            "went for absurdist humor, showed emotional range, or had particularly "
            "memorable moments.] "
            "\n\n"
            f"Thanks for playing, {player_name}! You brought great energy to the show!"
        )
        
        return closing


# ---------------- LiveKit Entry Point ----------------
def prewarm(proc: JobProcess):
    """Prewarm models before starting"""
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    """Main entry point for the LiveKit agent"""
    try:
        # Initialize the session
        session = AgentSession(
            stt=deepgram.STT(model="nova-3"),
            llm=google.LLM(model="gemini-2.5-flash"),
            tts=murf.TTS(
                voice="en-US-matthew",
                style="Conversation",
                tokenizer=tokenize.basic.SentenceTokenizer(min_sentence_len=2),
                text_pacing=True
            ),
            turn_detection=MultilingualModel(),
            vad=ctx.proc.userdata["vad"],
            preemptive_generation=True,
        )

        # Create improv battle agent
        agent = ImprovBattleAgent()

        # Connect to room first
        await ctx.connect()

        # Start session - LiveKit will automatically call on_enter()
        await session.start(
            agent=agent,
            room=ctx.room,
            room_input_options=RoomInputOptions(
                noise_cancellation=noise_cancellation.BVC()
            ),
        )
        
        logger.info("Improv Battle agent started successfully")
        
    except Exception as e:
        logger.error(f"Error in entrypoint: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))