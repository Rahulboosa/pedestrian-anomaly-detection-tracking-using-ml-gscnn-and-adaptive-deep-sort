from mailjet_rest import Client
import base64

# =====================
# Mailjet configuration
# =====================
MAILJET_API_KEY = "bb65e0c6acafb44b2eafc176151d088d"
MAILJET_API_SECRET = "34b1fc0e5671ebb5df845cc39437e8f9"

FROM_EMAIL = "shivakrishna6032@gmail.com"
TO_EMAIL = "shivaaaaaa07@gmail.com"

# =====================
# Send email function
# =====================
def send_email(subject, html, attachment_path=None):
    mailjet = Client(
        auth=(MAILJET_API_KEY, MAILJET_API_SECRET),
        version="v3.1"
    )

    attachments = []
    if attachment_path:
        with open(attachment_path, "rb") as f:
            attachments.append({
                "ContentType": "image/jpeg",
                "Filename": "alert.jpg",
                "Base64Content": base64.b64encode(f.read()).decode()
            })

    data = {
        "Messages": [
            {
                "From": {"Email": FROM_EMAIL},
                "To": [{"Email": TO_EMAIL}],
                "Subject": subject,
                "HTMLPart": html,
                "Attachments": attachments
            }
        ]
    }
    print("Sending email...", data)
    result = mailjet.send.create(data=data)
    print("Result", result)
    return 200 <= result.status_code < 300
