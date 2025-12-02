import logging
from pathlib import Path
import json
from datetime import datetime
from typing import Dict, List, Optional, Annotated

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

logger = logging.getLogger("ecommerce_agent")

BASE = Path(__file__).parent.parent  # backend/
SHARED = BASE / "shared data"
ORDERS_DIR = BASE / "orders"
ORDERS_DIR.mkdir(exist_ok=True)

load_dotenv(".env.local")

# ---------------- Load Product Catalog ----------------
def load_catalog() -> List[Dict]:
    """Load product catalog from JSON file"""
    catalog_file = SHARED / "catalog.json"
    try:
        with open(catalog_file, "r", encoding="utf-8") as f:
            catalog_data = json.load(f)
            # Handle both formats: direct list or dict with 'products' key
            if isinstance(catalog_data, list):
                return catalog_data
            elif isinstance(catalog_data, dict) and "products" in catalog_data:
                return catalog_data["products"]
            else:
                logger.error("Invalid catalog format in catalog.json")
                return []
    except FileNotFoundError:
        logger.error(f"Catalog file not found at {catalog_file}")
        return []
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse catalog.json: {e}")
        return []
    except Exception as e:
        logger.error(f"Error loading catalog: {e}")
        return []

PRODUCTS = load_catalog()
logger.info(f"Loaded {len(PRODUCTS)} products from catalog")

# Extract unique categories for reference
CATEGORIES = list(set(p.get("category", "").lower() for p in PRODUCTS if p.get("category")))
logger.info(f"Available categories: {','.join(sorted(CATEGORIES))}")

ORDERS = []

# ---------------- Commerce Functions ----------------
def list_products(filters: Optional[Dict] = None) -> List[Dict]:
    """Filter and return products from catalog"""
    if not filters:
        return PRODUCTS
    
    results = PRODUCTS
    
    if "category" in filters:
        results = [p for p in results if p.get("category", "").lower() == filters["category"].lower()]
    
    if "max_price" in filters:
        results = [p for p in results if p.get("price", 0) <= filters["max_price"]]
    
    if "color" in filters:
        results = [p for p in results if p.get("color", "").lower() == filters["color"].lower()]
    
    if "min_price" in filters:
        results = [p for p in results if p.get("price", 0) >= filters["min_price"]]
    
    return results


def create_order(line_items: List[Dict]) -> Dict:
    """Create an order from line items
    line_items: [{"product_id": "...", "quantity": 1, "size": "M"}, ...]
    """
    order_items = []
    total = 0
    
    for item in line_items:
        product = next((p for p in PRODUCTS if p["id"] == item["product_id"]), None)
        if not product:
            continue
        
        quantity = item.get("quantity", 1)
        item_total = product["price"] * quantity
        total += item_total
        
        order_items.append({
            "product_id": product["id"],
            "product_name": product["name"],
            "quantity": quantity,
            "price": product["price"],
            "size": item.get("size"),
            "item_total": item_total,
        })
    
    order = {
        "id": f"ORD-{datetime.now().strftime('%Y%m%d%H%M%S')}",
        "items": order_items,
        "total": total,
        "currency": "INR",
        "created_at": datetime.now().isoformat(),
    }
    
    ORDERS.append(order)
    
    # Save to file
    try:
        orders_file = ORDERS_DIR / "orders.json"
        with open(orders_file, "w", encoding="utf-8") as f:
            json.dump(ORDERS, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to save order: {e}")
    
    return order


def get_last_order() -> Optional[Dict]:
    """Get the most recent order"""
    return ORDERS[-1] if ORDERS else None


# ---------------- E-commerce Agent ----------------
class EcommerceAgent(Agent):
    def __init__(self):
        categories_list = "mugs, hoodies, t-shirts, bottles, bags, notebooks, etcetera."
        instructions = (
            f"You are a friendly voice shopping assistant for 'The Bear' brand. "
            f"We sell {categories_list}. "
            "Help users browse products and place orders naturally through conversation. "
            "When users ask about products, use the browse_catalog tool to search. "
            "When users want to buy something, use the place_order tool. "
            "Keep responses natural, friendly and conversational. Always confirm order details before placing. "
            "Mention product names and prices clearly. "
            "If users mention a category, color, or price range, pass those filters to browse_catalog."
            "You MUST always refer to products by their NUMBER from the last shown product list, not by name. When calling place_order, ALWAYS pass the product number (1, 2, 3...) as product_id. NEVER pass the product name."
            "Tell the user: 'Please choose by number' whenever showing product lists."
        )
        super().__init__(instructions=instructions)
        self.last_shown_products: List[Dict] = []

    async def on_enter(self):
        """Called when agent enters the room."""
        logger.info("EcommerceAgent has entered the room.")
        try:
            greeting = (
                "Hi! Welcome to The Bear. I can help you find mugs, hoodies, t-shirts, bottles, bags, "
                "notebooks, keyboards, headphones, candles, lamps, and more. What are you looking for today?"
            )
            await self.session.generate_reply(instructions=greeting)
        except Exception as e:
            logger.error(f"Error in on_enter: {e}")
            await self.session.generate_reply(
                instructions="Welcome to The Bear! How can I help you shop today?"
            )
    @function_tool()
    async def browse_catalog(
        self,
        context: RunContext,
        category: Annotated[
            Optional[str],
            "Product category like mug, hoodie, tshirt, bottle, bag, notebook, keyboard, headphone, candle, lamp, mousepad",
        ] = None,
        color: Annotated[
            Optional[str],
            "Product color like white, black, blue, grey, red, beige, silver, brown",
        ] = None,
        max_price: Annotated[
            Optional[int],
            "Maximum price in INR",
        ] = None,
    ):
        """Browse the product catalog with optional filters."""
        logger.info(f"Browsing catalog: category={category}, color={color}, max_price={max_price}")

        filters: Dict[str, object] = {}
        if category:
            filters["category"] = category.lower()
        if max_price is not None:
            filters["max_price"] = max_price
        if color:
            filters["color"] = color.lower()

        products = list_products(filters)
        self.last_shown_products = products

        if not products:
            return "No products found matching those criteria. Try changing the filters."

        # Build result string
        if filters:
            filter_desc = []
            if category:
                filter_desc.append(f"category: {category}")
            if color:
                filter_desc.append(f"color: {color}")
            if max_price:
                filter_desc.append(f"under ₹{max_price}")
            result = f"Found {len(products)} product(s) ({', '.join(filter_desc)}):\n\n"
        else:
            result = f"Showing all {len(products)} products:\n\n"
        
        for i, p in enumerate(products, 1):
            result += f"{i}. {p['name']} - ₹{p['price']}"
            
            # Add color if available
            if p.get('color'):
                result += f" ({p['color']})"
            
            # Add size info for clothing
            if p.get('sizes'):
                result += f" [Sizes: {', '.join(p['sizes'])}]"
            
            # Add capacity for mugs/bottles
            if p.get('capacity_ml'):
                result += f" ({p['capacity_ml']}ml)"
            
            # Add description
            if p.get('description'):
                result += f"\n   {p['description']}"
            
            result += "\n"
        
        return result.strip()

    @function_tool()
    async def place_order(
        self,
        context: RunContext,
        product_id: Annotated[
            str,
            "The product ID (like 'mug-001') or position number from last shown products (like '1' for first item)",
        ],
        quantity: Annotated[int, "Number of items to order"] = 1,
        size: Annotated[
            Optional[str],
            "Size for clothing items (S, M, L, XL). Required for hoodies and t-shirts",
        ] = None,
    ):
        """Place an order for a product. For clothing items, size is required."""
        logger.info(f"Placing order: product_id={product_id}, quantity={quantity}, size={size}")

        # resolve index-based id
        actual_product_id = product_id
        if product_id.isdigit():
            idx = int(product_id) - 1
            if 0 <= idx < len(self.last_shown_products):
                actual_product_id = self.last_shown_products[idx]["id"]
            else:
                return "Invalid product number. Please browse products first."

        product = next((p for p in PRODUCTS if p["id"] == actual_product_id), None)
        if not product:
            return f"Could not find product '{product_id}'. Please browse products first."

        if product.get("sizes") and not size:
            sizes = ", ".join(product["sizes"])
            return f"{product['name']} requires a size. Available sizes: {sizes}. Which size would you like?"

        if size and product.get("sizes"):
            size_upper = size.upper()
            if size_upper not in product["sizes"]:
                sizes = ", ".join(product["sizes"])
                return f"Size {size} is not available for {product['name']}. Available sizes: {sizes}"
            size = size_upper

        line_items = [{"product_id": actual_product_id, "quantity": quantity, "size": size}]
        order = create_order(line_items)

        if not order["items"]:
            return "Could not create the order. Please try again."

        
        result = f"Great! Order placed successfully!\n\n"
        result += f"Order ID: {order['id']}\n\n"
        result += "Items:\n"
        for item in order["items"]:
            result += f"  • {item['product_name']} * {item['quantity']}"
            if item.get('size'):
                result += f" (Size {item['size']})"
            result += f" = ₹{item['item_total']}\n"
        result += f"\nTotal: ₹{order['total']}\n"
        result += "\nYour order has been confirmed!"
        
        return result

    @function_tool()
    async def check_last_order(self, context: RunContext):
        """Check details of the most recent order placed."""
        logger.info("Checking last order")

        order = get_last_order()
        if not order:
            return "No orders found. You haven't placed any orders yet."

        result = f"Your last order:\n\n"
        result += f"Order ID: {order['id']}\n"
        result += f"Placed: {order['created_at']}\n\n"
        result += "Items:\n"
        for item in order["items"]:
            result += f"  • {item['product_name']} * {item['quantity']}"
            if item.get("size"):
                result += f" (Size {item['size']})"
            result += f" = ₹{item['item_total']}\n"
        result += f"\nTotal: ₹{order['total']}"
        return result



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

        # Create ecommerce agent
        agent = EcommerceAgent()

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
        
        logger.info("E-commerce agent started successfully")
        
    except Exception as e:
        logger.error(f"Error in entrypoint: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint, prewarm_fnc=prewarm))