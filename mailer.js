#!/usr/bin/env node
const nodemailer = require('nodemailer');

function readStdin() {
  return new Promise((resolve, reject) => {
    let data = '';
    process.stdin.setEncoding('utf8');
    process.stdin.on('data', chunk => data += chunk);
    process.stdin.on('end', () => resolve(data));
    process.stdin.on('error', reject);
  });
}

async function main() {
  try {
    const input = await readStdin();
    const payload = JSON.parse(input || '{}');

    const host = process.env.SMTP_HOST;
    const port = parseInt(process.env.SMTP_PORT || '587', 10);
    const user = process.env.SMTP_USER;
    const pass = process.env.SMTP_PASS;
    const secure = (process.env.SMTP_SECURE || 'false').toLowerCase() === 'true';

    if (!host || !user || !pass) {
      console.error('Missing SMTP config. Set SMTP_HOST, SMTP_USER, SMTP_PASS.');
      process.exit(2);
    }

    const transporter = nodemailer.createTransport({
      host,
      port,
      secure,
      auth: { user, pass }
    });

    const msg = {
      from: payload.from,
      to: payload.to,
      subject: payload.subject,
      html: payload.html,
      attachments: []
    };

    if (payload.attachment) {
      msg.attachments.push({
        filename: payload.attachment.filename,
        content: Buffer.from(payload.attachment.content_base64, 'base64'),
        contentType: payload.attachment.content_type
      });
    }

    const info = await transporter.sendMail(msg);
    console.log(JSON.stringify({ ok: true, messageId: info.messageId }));
    process.exit(0);

  } catch (err) {
    console.error(err && err.stack ? err.stack : err.toString());
    process.exit(1);
  }
}

main();
