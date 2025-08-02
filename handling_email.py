import smtplib
import os
import logging
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from dotenv import load_dotenv
import traceback
import base64
from PIL import Image
import io

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Load the sender email credentials from the .env file
load_dotenv()
SENDER_EMAIL = os.getenv('SENDER_EMAIL', '____gmail.com')
SENDER_PASSWORD = os.getenv('SENDER_PASSWORD')

if not SENDER_PASSWORD:
    logger.error("SENDER_PASSWORD not found in environment variables")
    raise ValueError("SENDER_PASSWORD is missing. Please check your .env file.")

def send_violation_email(image_base64, timestamp, track_id, missing_items):
    logger.debug("Entering send_violation_email function with base64 image data.")
    
    msg = MIMEMultipart()

    recipients = ["asfandyarasfi21@gmail.com"]
    msg['From'] = SENDER_EMAIL
    msg['To'] = ", ".join(recipients)
    msg['Subject'] = f"PPE Violation Detected - {timestamp}"

    body = f"""
    <h1>PPE Violation Detected</h1>
    <p>Time: {timestamp}</p>
    <p>Person ID: {track_id}</p>
    <p>Missing Items: {', '.join(missing_items)}</p>
    <p>Please see the attached image for details.</p>
    """
    msg.attach(MIMEText(body, 'html'))

    # Decode the base64 image
    image_data = base64.b64decode(image_base64)
    
    # Attach the image with the proper MIME type based on format
    image = MIMEImage(image_data, _subtype="jpeg")  # or "png" if the image format is PNG
    image.add_header('Content-ID', '<image1>')
    image.add_header('Content-Disposition', 'inline', filename='violation.jpg')
    msg.attach(image)

    logger.debug("Image attached successfully to the email.")
    
    try:
        # Set up the SMTP server and send the email
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, recipients, msg.as_string())
            logger.info("Email sent successfully.")
    except Exception as e:
        logger.error(f"Error sending email: {str(e)}")
        raise


def handle_violation(image_base64, timestamp, track_id, missing_items):
    logger.info(f"Handling violation for track_id {track_id} at {timestamp}")
    
    try:
        send_violation_email(image_base64, timestamp, track_id, missing_items)
        logger.info("Violation email sent successfully.")
    except Exception as e:
        logger.error(f"Error in handle_violation: {str(e)}")
        logger.error(traceback.format_exc())
        raise

if __name__ == "__main__":
    # Test code
    img = Image.new('RGB', (100, 100), color = 'red')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    
    # Convert image to base64
    img_base64 = base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')

    test_timestamp = "20240913_212433"
    test_track_id = "10"
    test_missing_items = ["helmet", "gloves"]
    
    try:
        handle_violation(img_base64, test_timestamp, test_track_id, test_missing_items)
        print("Test email sent successfully.")
    except Exception as e:
        print(f"Test failed: {str(e)}")
        traceback.print_exc()