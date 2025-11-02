"""
3D Avatar rendering for sign language animation.
Maps gloss sequences to 3D avatar gestures with smooth transitions.
"""

from typing import List, Dict, Tuple, Optional, Any
from pathlib import Path
import numpy as np
from src.utils import logger
from dataclasses import dataclass
import json


@dataclass
class AnimationFrame:
    """Single animation frame data."""
    timestamp: float
    joint_positions: Dict[str, np.ndarray]
    facial_expression: str
    head_position: np.ndarray


@dataclass
class AvatarAnimation:
    """Complete avatar animation sequence."""
    gloss_sequence: List[str]
    frames: List[AnimationFrame]
    duration: float
    emotion: str = "neutral"


class SignAvatarRenderer:
    """
    3D Avatar renderer for sign language animation.
    Provides gesture mapping and animation playback.
    """

    # Expanded gesture library with medical and common terms
    GESTURE_LIBRARY = {
        # Original gestures
        "HOW": {
            "duration": 1.0,
            "hand_shape": "5-HAND",
            "movement": "arc_upward",
            "location": "face",
            "hand_positions": {"left": [-0.4, 1.5, 0.2], "right": [0.4, 1.5, 0.2]}
        },
        "YOU": {
            "duration": 0.5,
            "hand_shape": "POINT",
            "movement": "point_forward",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.3, 1.3, 0.4]}
        },
        "FEEL": {
            "duration": 1.5,
            "hand_shape": "MIDDLE",
            "movement": "circular_on_chest",
            "location": "chest",
            "hand_positions": {"left": [-0.2, 1.2, 0.1], "right": [0.2, 1.2, 0.1]}
        },
        "TODAY": {
            "duration": 0.5,
            "hand_shape": "5-HAND",
            "movement": "tap_downward",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.4, 0.2], "right": [0.3, 1.4, 0.2]}
        },
        "WHERE": {
            "duration": 1.0,
            "hand_shape": "1-HAND",
            "movement": "side_to_side",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.4, 0.2], "right": [0.3, 1.4, 0.2]}
        },
        "HURT": {
            "duration": 1.0,
            "hand_shape": "CLAW",
            "movement": "shake",
            "location": "forward",
            "emotion": "pain",
            "hand_positions": {"left": [-0.3, 1.3, 0.3], "right": [0.3, 1.3, 0.3]}
        },
        "TAKE": {
            "duration": 1.0,
            "hand_shape": "C-HAND",
            "movement": "grab_forward",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.3, 0.2], "right": [0.3, 1.3, 0.3]}
        },
        "TWO": {
            "duration": 0.5,
            "hand_shape": "2-HAND",
            "movement": "static",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.4, 0.2], "right": [0.3, 1.4, 0.2]}
        },
        "TABLET": {
            "duration": 1.0,
            "hand_shape": "SQUARE",
            "movement": "tap_fingers",
            "location": "palm",
            "hand_positions": {"left": [-0.2, 1.3, 0.2], "right": [0.2, 1.3, 0.2]}
        },
        "TWICE": {
            "duration": 1.0,
            "hand_shape": "2-HAND",
            "movement": "double_tap",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.4, 0.2], "right": [0.3, 1.4, 0.2]}
        },
        "DAY": {
            "duration": 0.5,
            "hand_shape": "HORIZONTAL",
            "movement": "slide_forward",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.3, 0.2], "right": [0.3, 1.3, 0.2]}
        },
        "DRINK": {
            "duration": 1.0,
            "hand_shape": "C-HAND",
            "movement": "lift_to_mouth",
            "location": "mouth",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.15, 1.55, 0.2]}
        },
        "LOTS": {
            "duration": 1.0,
            "hand_shape": "5-HAND",
            "movement": "expand",
            "location": "forward",
            "hand_positions": {"left": [-0.5, 1.3, 0.2], "right": [0.5, 1.3, 0.2]}
        },
        "WATER": {
            "duration": 1.0,
            "hand_shape": "W",
            "movement": "shake",
            "location": "mouth",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.15, 1.55, 0.2]}
        },
        "GET": {
            "duration": 1.0,
            "hand_shape": "C-HAND",
            "movement": "grab_upward",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.2, 0.2], "right": [0.3, 1.2, 0.2]}
        },
        "ENOUGH": {
            "duration": 1.0,
            "hand_shape": "FLAT",
            "movement": "push_down",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.4, 0.2], "right": [0.3, 1.4, 0.2]}
        },
        "REST": {
            "duration": 1.5,
            "hand_shape": "FLAT",
            "movement": "fold_hands",
            "location": "chest",
            "emotion": "relaxed",
            "hand_positions": {"left": [-0.15, 1.2, 0.15], "right": [0.15, 1.2, 0.15]}
        },
        "PLEASE": {
            "duration": 0.5,
            "hand_shape": "FLAT",
            "movement": "circular_on_chest",
            "location": "chest",
            "emotion": "polite",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.15, 1.25, 0.15]}
        },
        "OPEN": {
            "duration": 1.0,
            "hand_shape": "FLAT",
            "movement": "spread",
            "location": "forward",
            "hand_positions": {"left": [-0.4, 1.3, 0.2], "right": [0.4, 1.3, 0.2]}
        },
        "MOUTH": {
            "duration": 0.5,
            "hand_shape": "5-HAND",
            "movement": "point_to_face",
            "location": "mouth",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.1, 1.45, 0.2]}
        },
        # Medical terms
        "PAIN": {
            "duration": 1.0,
            "hand_shape": "CLAW",
            "movement": "shake",
            "location": "forward",
            "emotion": "pain",
            "hand_positions": {"left": [-0.3, 1.3, 0.3], "right": [0.3, 1.3, 0.3]}
        },
        "MEDICINE": {
            "duration": 1.2,
            "hand_shape": "PILL",
            "movement": "to_mouth",
            "location": "mouth",
            "hand_positions": {"left": [-0.3, 1.2, 0.0], "right": [0.15, 1.5, 0.2]}
        },
        "DOCTOR": {
            "duration": 1.0,
            "hand_shape": "D-HAND",
            "movement": "tap_wrist",
            "location": "wrist",
            "hand_positions": {"left": [-0.25, 1.3, 0.15], "right": [0.0, 1.3, 0.15]}
        },
        "HOSPITAL": {
            "duration": 1.2,
            "hand_shape": "H-HAND",
            "movement": "cross_chest",
            "location": "chest",
            "hand_positions": {"left": [-0.2, 1.3, 0.1], "right": [0.2, 1.3, 0.1]}
        },
        "SICK": {
            "duration": 1.0,
            "hand_shape": "MIDDLE",
            "movement": "touch_forehead",
            "location": "face",
            "emotion": "sick",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.1, 1.6, 0.1]}
        },
        "HELP": {
            "duration": 1.0,
            "hand_shape": "FIST",
            "movement": "lift_up",
            "location": "forward",
            "hand_positions": {"left": [-0.2, 1.3, 0.2], "right": [0.2, 1.3, 0.2]}
        },
        "NEED": {
            "duration": 1.0,
            "hand_shape": "X-HAND",
            "movement": "pull_down",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.4, 0.2], "right": [0.3, 1.4, 0.2]}
        },
        "WANT": {
            "duration": 1.0,
            "hand_shape": "CLAW",
            "movement": "pull_toward",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.3, 0.3], "right": [0.3, 1.3, 0.3]}
        },
        "YES": {
            "duration": 0.5,
            "hand_shape": "FIST",
            "movement": "nod",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.3, 1.4, 0.2]}
        },
        "NO": {
            "duration": 0.5,
            "hand_shape": "3-FINGER",
            "movement": "close",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.3, 1.4, 0.2]}
        },
        "NOT": {
            "duration": 0.6,
            "hand_shape": "THUMB",
            "movement": "out_from_chin",
            "location": "face",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.1, 1.5, 0.25]}
        },
        "THANK": {
            "duration": 1.0,
            "hand_shape": "FLAT",
            "movement": "from_chin_forward",
            "location": "face",
            "emotion": "grateful",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.1, 1.5, 0.3]}
        },
        "SORRY": {
            "duration": 1.0,
            "hand_shape": "FIST",
            "movement": "circular_on_chest",
            "location": "chest",
            "emotion": "apologetic",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.15, 1.25, 0.15]}
        },
        "UNDERSTAND": {
            "duration": 1.0,
            "hand_shape": "1-HAND",
            "movement": "flick_up",
            "location": "face",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.15, 1.55, 0.15]}
        },
        "KNOW": {
            "duration": 0.8,
            "hand_shape": "FLAT",
            "movement": "tap_temple",
            "location": "face",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.15, 1.6, 0.1]}
        },
        "GOOD": {
            "duration": 0.8,
            "hand_shape": "FLAT",
            "movement": "from_chin_down",
            "location": "face",
            "emotion": "positive",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.1, 1.5, 0.2]}
        },
        "BAD": {
            "duration": 0.8,
            "hand_shape": "FLAT",
            "movement": "from_chin_flip",
            "location": "face",
            "emotion": "negative",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.1, 1.5, 0.2]}
        },
        "EAT": {
            "duration": 1.0,
            "hand_shape": "FLAT-O",
            "movement": "to_mouth",
            "location": "mouth",
            "hand_positions": {"left": [-0.3, 1.2, 0.0], "right": [0.15, 1.5, 0.2]}
        },
        "SLEEP": {
            "duration": 1.5,
            "hand_shape": "FLAT",
            "movement": "to_cheek",
            "location": "face",
            "emotion": "tired",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.15, 1.55, 0.05]}
        },
        "MORNING": {
            "duration": 1.0,
            "hand_shape": "FLAT",
            "movement": "sunrise",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.2, 0.2], "right": [0.3, 1.4, 0.2]}
        },
        "NIGHT": {
            "duration": 1.0,
            "hand_shape": "FLAT",
            "movement": "sunset",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.4, 0.2], "right": [0.3, 1.2, 0.2]}
        },
        "TIME": {
            "duration": 0.8,
            "hand_shape": "1-HAND",
            "movement": "tap_wrist",
            "location": "wrist",
            "hand_positions": {"left": [-0.25, 1.3, 0.15], "right": [0.0, 1.3, 0.15]}
        },
        "WAIT": {
            "duration": 1.2,
            "hand_shape": "5-HAND",
            "movement": "wiggle",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.3, 0.2], "right": [0.3, 1.3, 0.2]}
        },
        # Food and meal related signs
        "BREAKFAST": {
            "duration": 1.5,
            "hand_shape": "FLAT-O",
            "movement": "to_mouth_morning",
            "location": "mouth",
            "hand_positions": {"left": [-0.3, 1.2, 0.0], "right": [0.15, 1.5, 0.2]}
        },
        "LUNCH": {
            "duration": 1.0,
            "hand_shape": "L-HAND",
            "movement": "to_mouth",
            "location": "mouth",
            "hand_positions": {"left": [-0.3, 1.2, 0.0], "right": [0.15, 1.5, 0.2]}
        },
        "DINNER": {
            "duration": 1.2,
            "hand_shape": "D-HAND",
            "movement": "to_mouth",
            "location": "mouth",
            "hand_positions": {"left": [-0.3, 1.2, 0.0], "right": [0.15, 1.5, 0.2]}
        },
        "AND": {
            "duration": 0.5,
            "hand_shape": "5-HAND",
            "movement": "close_to_flat",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.3, 0.2], "right": [0.3, 1.3, 0.2]}
        },
        "ONLY": {
            "duration": 0.8,
            "hand_shape": "1-HAND",
            "movement": "twist",
            "location": "forward",
            "hand_positions": {"left": [-0.3, 1.3, 0.0], "right": [0.3, 1.4, 0.2]}
        },
        "FOOD": {
            "duration": 1.0,
            "hand_shape": "FLAT-O",
            "movement": "to_mouth_repeat",
            "location": "mouth",
            "hand_positions": {"left": [-0.3, 1.2, 0.0], "right": [0.15, 1.5, 0.2]}
        },
    }

    def __init__(self, avatar_type: str = "default"):
        """
        Initialize avatar renderer.
        
        Args:
            avatar_type: Type of avatar to use
        """
        self.avatar_type = avatar_type
        self.cache = {}
        logger.info(
            f"Initialized SignAvatarRenderer with {avatar_type} avatar")
        logger.info(f"Loaded {len(self.GESTURE_LIBRARY)} gestures")

    def get_gesture_for_gloss(self, gloss: str) -> Optional[Dict]:
        """Get gesture information for a gloss sign."""
        gloss_upper = gloss.upper().strip()
        return self.GESTURE_LIBRARY.get(gloss_upper)

    def map_gloss_to_animation(self, gloss_sequence: List[str],
                               emotion: str = "neutral") -> AvatarAnimation:
        """
        Map sequence of glosses to animation frames.
        
        Args:
            gloss_sequence: List of gloss tokens
            emotion: Overall emotion/expression
        
        Returns:
            AvatarAnimation object
        """
        # Check cache
        cache_key = "|".join(gloss_sequence) + f"|{emotion}"
        if cache_key in self.cache:
            logger.debug(f"Using cached animation for: {cache_key}")
            return self.cache[cache_key]

        frames = []
        current_time = 0.0
        unknown_signs = []

        for i, gloss_token in enumerate(gloss_sequence):
            gesture = self.get_gesture_for_gloss(gloss_token)

            if gesture:
                duration = gesture.get("duration", 1.0)

                # Create frame at start of gesture
                frame = self._create_animation_frame(
                    timestamp=current_time,
                    gesture=gesture,
                    emotion=emotion
                )
                frames.append(frame)

                # Create transition frame
                transition_frame = self._create_animation_frame(
                    timestamp=current_time + duration * 0.5,
                    gesture=gesture,
                    emotion=emotion,
                    is_transition=True
                )
                frames.append(transition_frame)

                current_time += duration
            else:
                # Fallback for unknown signs
                unknown_signs.append(gloss_token)
                logger.warning(f"Unknown sign: {gloss_token}, using fallback")

                # Create fallback gesture
                fallback_gesture = {
                    "duration": 0.8,
                    "hand_shape": "5-HAND",
                    "movement": "static",
                    "location": "forward",
                    "hand_positions": {"left": [-0.3, 1.3, 0.2], "right": [0.3, 1.3, 0.2]}
                }

                frame = self._create_animation_frame(
                    timestamp=current_time,
                    gesture=fallback_gesture,
                    emotion=emotion
                )
                frames.append(frame)
                current_time += fallback_gesture["duration"]

            # Add pause between signs (except last)
            if i < len(gloss_sequence) - 1:
                current_time += 0.2

        animation = AvatarAnimation(
            gloss_sequence=gloss_sequence,
            frames=frames,
            duration=current_time,
            emotion=emotion
        )

        # Store unknown signs in animation for fallback display
        animation.unknown_signs = unknown_signs

        # Cache animation
        self.cache[cache_key] = animation

        return animation

    def _create_animation_frame(self, timestamp: float, gesture: Dict,
                                emotion: str, is_transition: bool = False) -> AnimationFrame:
        """
        Create a single animation frame from gesture data.
        
        Args:
            timestamp: Frame timestamp
            gesture: Gesture dictionary
            emotion: Facial emotion
            is_transition: Whether this is a transition frame
        
        Returns:
            AnimationFrame object
        """
        # Get hand positions from gesture or use defaults
        hand_pos = gesture.get("hand_positions", {
            "left": [-0.3, 1.3, 0.0],
            "right": [0.3, 1.3, 0.0]
        })

        # Simulate joint positions
        joint_positions = {
            "head": np.array([0.0, 1.7, 0.0]),
            "left_shoulder": np.array([-0.2, 1.4, 0.0]),
            "right_shoulder": np.array([0.2, 1.4, 0.0]),
            "left_hand": np.array(hand_pos["left"]),
            "right_hand": np.array(hand_pos["right"])
        }

        # Adjust facial expression based on emotion
        facial_expression = emotion
        if "emotion" in gesture:
            facial_expression = gesture["emotion"]

        # Head position (slight nod for emphasis)
        head_position = np.array([0.0, 1.7, 0.0])
        if is_transition:
            head_position[1] -= 0.03  # Slight nod

        return AnimationFrame(
            timestamp=timestamp,
            joint_positions=joint_positions,
            facial_expression=facial_expression,
            head_position=head_position
        )

    def render_animation_html(self, animation: AvatarAnimation) -> str:
        """
        Render animation as interactive HTML with CSS animations.
        
        Returns:
            HTML string for display with actual animation
        """
        if not animation.frames:
            return "<div>No animation data</div>"

        # Collect all frame data for animation
        frame_data = []
        for frame in animation.frames:
            lh = frame.joint_positions["left_hand"]
            rh = frame.joint_positions["right_hand"]
            head = frame.head_position

            frame_data.append({
                "lh_x": 50 + (lh[0] * 100),
                "lh_y": 100 - (lh[1] * 50),
                "rh_x": 50 + (rh[0] * 100),
                "rh_y": 100 - (rh[1] * 50),
                "h_x": 50 + (head[0] * 100),
                "h_y": 100 - (head[1] * 50),
            })

        # Use first frame for initial display
        first_frame = frame_data[0]

        # Emotion colors
        emotion_colors = {
            "neutral": "#4A90E2",
            "pain": "#E74C3C",
            "relaxed": "#27AE60",
            "polite": "#9B59B6",
            "sick": "#95A5A6",
            "grateful": "#F39C12",
            "apologetic": "#E67E22",
            "positive": "#2ECC71",
            "negative": "#C0392B",
            "tired": "#7F8C8D"
        }

        emotion_color = emotion_colors.get(animation.emotion, "#4A90E2")

        # Build HTML with JavaScript animation
        html = f"""
        <div style="width: 100%; max-width: 700px; margin: 0 auto; position: relative;">
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        border-radius: 20px; padding: 30px; box-shadow: 0 10px 40px rgba(0,0,0,0.2);">
                
                <!-- Info Header -->
                <div style="background: rgba(255,255,255,0.95); border-radius: 15px; padding: 15px; margin-bottom: 20px;">
                    <div style="font-size: 24px; font-weight: bold; color: #2c3e50; margin-bottom: 10px; text-align: center;">
                        🧏 Sign Language Animation
                    </div>
                    <div style="display: flex; justify-content: space-around; flex-wrap: wrap; gap: 10px;">
                        <div style="text-align: center;">
                            <div style="font-size: 12px; color: #7f8c8d;">Duration</div>
                            <div style="font-size: 18px; font-weight: bold; color: {emotion_color};">
                                {animation.duration:.1f}s
                            </div>
                        </div>
                        <div style="text-align: center;">
                            <div style="font-size: 12px; color: #7f8c8d;">Signs</div>
                            <div style="font-size: 18px; font-weight: bold; color: {emotion_color};">
                                {len(animation.gloss_sequence)}
                            </div>
                        </div>
                        <div style="text-align: center;">
                            <div style="font-size: 12px; color: #7f8c8d;">Emotion</div>
                            <div style="font-size: 18px; font-weight: bold; color: {emotion_color};">
                                {animation.emotion.title()}
                            </div>
                        </div>
                    </div>
                </div>
                
                <!-- Gloss Sequence -->
                <div style="background: rgba(255,255,255,0.95); border-radius: 15px; padding: 15px; margin-bottom: 20px;">
                    <div style="font-size: 14px; color: #7f8c8d; margin-bottom: 8px; text-align: center;">
                        Sign Sequence
                    </div>
                    <div style="display: flex; flex-wrap: wrap; justify-content: center; gap: 8px;">
        """

        # Add gloss tokens as badges
        for i, gloss in enumerate(animation.gloss_sequence):
            is_unknown = hasattr(
                animation, 'unknown_signs') and gloss in animation.unknown_signs
            badge_color = "#E74C3C" if is_unknown else emotion_color
            badge_icon = "❓" if is_unknown else "✅"

            html += f"""
                        <div id="badge-{i}" style="background: {badge_color}; color: white; padding: 8px 16px; 
                                    border-radius: 20px; font-weight: bold; font-size: 14px;
                                    box-shadow: 0 2px 8px rgba(0,0,0,0.15); transition: all 0.3s;">
                            {badge_icon} {gloss}
                        </div>
            """

        html += f"""
                    </div>
                </div>
                
                <!-- Avatar Container -->
                <div style="background: rgba(255,255,255,0.95); border-radius: 15px; padding: 30px; 
                            position: relative; height: 400px; overflow: hidden;">
                    
                    <!-- Head -->
                    <div id="avatar-head" style="position: absolute; left: {first_frame['h_x']}%; top: {first_frame['h_y']}%; 
                                transform: translate(-50%, -50%);
                                width: 80px; height: 80px; background: {emotion_color};
                                border-radius: 50%; border: 4px solid white;
                                box-shadow: 0 4px 15px rgba(0,0,0,0.2);
                                display: flex; align-items: center; justify-content: center;
                                font-size: 40px; transition: all 0.5s ease;">
                        😊
                    </div>
                    
                    <!-- Body -->
                    <div id="avatar-body" style="position: absolute; left: 50%; top: {first_frame['h_y'] + 15}%; 
                                transform: translateX(-50%);
                                width: 60px; height: 120px; background: {emotion_color};
                                border-radius: 30px; border: 3px solid white;
                                box-shadow: 0 4px 15px rgba(0,0,0,0.2); transition: all 0.5s ease;">
                    </div>
                    
                    <!-- Left Hand -->
                    <div id="avatar-left-hand" style="position: absolute; left: {first_frame['lh_x']}%; top: {first_frame['lh_y']}%; 
                                transform: translate(-50%, -50%);
                                width: 50px; height: 50px; background: {emotion_color};
                                border-radius: 50%; border: 3px solid white;
                                box-shadow: 0 4px 12px rgba(0,0,0,0.2); transition: all 0.5s ease;
                                display: flex; align-items: center; justify-content: center;
                                font-size: 24px;">
                        👈
                    </div>
                    
                    <!-- Right Hand -->
                    <div id="avatar-right-hand" style="position: absolute; left: {first_frame['rh_x']}%; top: {first_frame['rh_y']}%; 
                                transform: translate(-50%, -50%);
                                width: 50px; height: 50px; background: {emotion_color};
                                border-radius: 50%; border: 3px solid white;
                                box-shadow: 0 4px 12px rgba(0,0,0,0.2); transition: all 0.5s ease;
                                display: flex; align-items: center; justify-content: center;
                                font-size: 24px;">
                        👉
                    </div>
                    
                    <!-- Arms (SVG) -->
                    <svg id="avatar-arms" style="position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none;">
                        <line id="left-arm" x1="50%" y1="{first_frame['h_y'] + 12}%" x2="{first_frame['lh_x']}%" y2="{first_frame['lh_y']}%" 
                              stroke="white" stroke-width="6" stroke-linecap="round" opacity="0.8"
                              style="transition: all 0.5s ease;"/>
                        <line id="right-arm" x1="50%" y1="{first_frame['h_y'] + 12}%" x2="{first_frame['rh_x']}%" y2="{first_frame['rh_y']}%" 
                              stroke="white" stroke-width="6" stroke-linecap="round" opacity="0.8"
                              style="transition: all 0.5s ease;"/>
                    </svg>
                    
                    <!-- Animation Controls -->
                    <div style="position: absolute; bottom: 10px; left: 50%; transform: translateX(-50%); 
                                display: flex; gap: 10px; z-index: 10;">
                        <button onclick="playAnimation()" style="background: {emotion_color}; color: white; 
                                border: none; padding: 10px 20px; border-radius: 20px; cursor: pointer;
                                font-weight: bold; box-shadow: 0 2px 8px rgba(0,0,0,0.2);">
                            ▶️ Play
                        </button>
                        <button onclick="stopAnimation()" style="background: #E74C3C; color: white; 
                                border: none; padding: 10px 20px; border-radius: 20px; cursor: pointer;
                                font-weight: bold; box-shadow: 0 2px 8px rgba(0,0,0,0.2);">
                            ⏹️ Stop
                        </button>
                    </div>
                </div>
        """

        # Add warning for unknown signs
        if hasattr(animation, 'unknown_signs') and animation.unknown_signs:
            html += f"""
                <div style="background: #FFF3CD; border: 2px solid #FFC107; 
                            border-radius: 15px; padding: 15px; margin-top: 20px;">
                    <div style="color: #856404; font-weight: bold; margin-bottom: 8px; display: flex; align-items: center;">
                        <span style="font-size: 20px; margin-right: 8px;">⚠️</span>
                        Unknown Signs Detected
                    </div>
                    <div style="color: #664D03; font-size: 14px; line-height: 1.6;">
                        The following signs are not in our gesture library: 
                        <strong>{', '.join(animation.unknown_signs)}</strong>
                        <br><br>
                        💡 These will use a generic gesture. Consider adding them to the library for better accuracy!
                    </div>
                </div>
            """

        html += """
            </div>
            
            <script>
                let animationInterval = null;
                let currentFrame = 0;
                
                const frames = """ + str(frame_data).replace("'", '"') + """;
                
                function updateAvatar(frameData) {
                    const head = document.getElementById('avatar-head');
                    const leftHand = document.getElementById('avatar-left-hand');
                    const rightHand = document.getElementById('avatar-right-hand');
                    const leftArm = document.getElementById('left-arm');
                    const rightArm = document.getElementById('right-arm');
                    const body = document.getElementById('avatar-body');
                    
                    if (head) {
                        head.style.left = frameData.h_x + '%';
                        head.style.top = frameData.h_y + '%';
                    }
                    
                    if (leftHand) {
                        leftHand.style.left = frameData.lh_x + '%';
                        leftHand.style.top = frameData.lh_y + '%';
                    }
                    
                    if (rightHand) {
                        rightHand.style.left = frameData.rh_x + '%';
                        rightHand.style.top = frameData.rh_y + '%';
                    }
                    
                    if (leftArm) {
                        leftArm.setAttribute('x2', frameData.lh_x + '%');
                        leftArm.setAttribute('y2', frameData.lh_y + '%');
                    }
                    
                    if (rightArm) {
                        rightArm.setAttribute('x2', frameData.rh_x + '%');
                        rightArm.setAttribute('y2', frameData.rh_y + '%');
                    }
                    
                    if (body) {
                        body.style.top = (frameData.h_y + 15) + '%';
                    }
                }
                
                function playAnimation() {
                    if (animationInterval) return;
                    
                    currentFrame = 0;
                    animationInterval = setInterval(() => {
                        if (currentFrame >= frames.length) {
                            currentFrame = 0;
                        }
                        
                        updateAvatar(frames[currentFrame]);
                        
                        // Highlight current badge
                        const badgeIndex = Math.floor(currentFrame / 2);
                        for (let i = 0; i < """ + str(len(animation.gloss_sequence)) + """; i++) {
                            const badge = document.getElementById('badge-' + i);
                            if (badge) {
                                if (i === badgeIndex) {
                                    badge.style.transform = 'scale(1.1)';
                                    badge.style.boxShadow = '0 4px 16px rgba(0,0,0,0.3)';
                                } else {
                                    badge.style.transform = 'scale(1)';
                                    badge.style.boxShadow = '0 2px 8px rgba(0,0,0,0.15)';
                                }
                            }
                        }
                        
                        currentFrame++;
                    }, 500);
                }
                
                function stopAnimation() {
                    if (animationInterval) {
                        clearInterval(animationInterval);
                        animationInterval = null;
                        currentFrame = 0;
                        updateAvatar(frames[0]);
                        
                        // Reset all badges
                        for (let i = 0; i < """ + str(len(animation.gloss_sequence)) + """; i++) {
                            const badge = document.getElementById('badge-' + i);
                            if (badge) {
                                badge.style.transform = 'scale(1)';
                                badge.style.boxShadow = '0 2px 8px rgba(0,0,0,0.15)';
                            }
                        }
                    }
                }
                
                // Auto-play on load
                setTimeout(() => {
                    playAnimation();
                }, 1000);
            </script>
        </div>
        """

        return html

    def render_animation_preview(self, animation: AvatarAnimation) -> str:
        """
        Render animation preview (returns HTML string).
        This is the method called by Streamlit app.
        
        Returns:
            HTML string for display
        """
        logger.info(
            f"Rendering HTML animation with {len(animation.frames)} frames")
        return self.render_animation_html(animation)

    def export_animation_bvh(self, animation: AvatarAnimation, output_path: Path):
        """
        Export animation as BVH file for Blender.
        Simplified BVH format.
        """
        logger.info(f"Exporting animation to BVH: {output_path}")

        with open(output_path, 'w') as f:
            # Write BVH header
            f.write("HIERARCHY\n")
            f.write("ROOT Hips\n")
            f.write("{\n")
            f.write("\tOFFSET 0.0 1.0 0.0\n")
            f.write(
                "\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n")
            f.write("\tJOINT LeftShoulder\n")
            f.write("\t{\n")
            f.write("\t\tOFFSET -0.2 0.0 0.0\n")
            f.write("\t\tCHANNELS 3 Zrotation Xrotation Yrotation\n")
            f.write("\t\tEnd Site\n")
            f.write("\t\t{\n")
            f.write("\t\t\tOFFSET 0.0 -0.3 0.0\n")
            f.write("\t\t}\n")
            f.write("\t}\n")
            f.write("\tJOINT RightShoulder\n")
            f.write("\t{\n")
            f.write("\t\tOFFSET 0.2 0.0 0.0\n")
            f.write("\t\tCHANNELS 3 Zrotation Xrotation Yrotation\n")
            f.write("\t\tEnd Site\n")
            f.write("\t\t{\n")
            f.write("\t\t\tOFFSET 0.0 -0.3 0.0\n")
            f.write("\t\t}\n")
            f.write("\t}\n")
            f.write("}\n")
            f.write("MOTION\n")
            f.write(f"Frames: {len(animation.frames)}\n")
            f.write("Frame Time: 0.033333\n")

            # Write motion data
            for frame in animation.frames:
                # Simplified keyframe data
                data = "0.0 1.0 0.0 0 0 0 0 0 0 0 0 0"
                f.write(f"{data}\n")

        logger.info("BVH export complete")


def main():
    """Test the avatar renderer."""
    renderer = SignAvatarRenderer()

    # Test gloss sequence
    gloss_seq = ["HOW", "YOU", "FEEL", "TODAY"]

    animation = renderer.map_gloss_to_animation(gloss_seq, emotion="neutral")

    print(f"Animation duration: {animation.duration}s")
    print(f"Number of frames: {len(animation.frames)}")
    print(f"Gloss sequence: {animation.gloss_sequence}")

    # Test with food/meal signs
    gloss_seq_food = ["NOT", "BREAKFAST", "ONLY", "LUNCH", "AND", "DINNER"]
    animation_food = renderer.map_gloss_to_animation(
        gloss_seq_food, emotion="neutral")
    print(f"\nFood signs test:")
    print(f"Animation duration: {animation_food.duration}s")
    print(
        f"Unknown signs: {animation_food.unknown_signs if hasattr(animation_food, 'unknown_signs') else 'None'}")

    # Export to BVH
    output_path = Path("test_animation.bvh")
    renderer.export_animation_bvh(animation, output_path)
    print(f"\nExported to {output_path}")

    # Generate HTML preview
    html = renderer.render_animation_html(animation_food)
    html_path = Path("test_animation.html")
    with open(html_path, 'w') as f:
        f.write(html)
    print(f"HTML preview saved to {html_path}")
    print("Open this file in a web browser to see the animation!")


if __name__ == "__main__":
    main()
