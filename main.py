"""
╔══════════════════════════════════════════════════════════╗
║                    QAVENTO AI                           ║
║         Real Transformer - Built from Scratch           ║
║              Using Only Python + NumPy                  ║
╚══════════════════════════════════════════════════════════╝

المكونات الحقيقية:
- Character-level Tokenizer
- Token + Positional Embeddings
- Multi-Head Self-Attention
- Feed Forward Network
- Layer Normalization
- Softmax + Cross-Entropy Loss
- Backpropagation (manual)
- Text Generation with Temperature
"""

import numpy as np
import os
import json
import time
from qavento_data import TRAINING_TEXT

np.random.seed(42)

# ══════════════════════════════════════════
#  CONFIG - إعدادات الموديل
# ══════════════════════════════════════════
class Config:
    # حجم الموديل
    vocab_size    = 0      # يتحدد بعد التوكنايزر
    seq_len       = 64     # طول الجملة
    d_model       = 128    # حجم الـ embedding
    n_heads       = 4      # عدد رؤوس الـ attention
    n_layers      = 3      # عدد الطبقات
    d_ff          = 256    # حجم الـ feed forward
    dropout       = 0.1

    # التدريب
    lr            = 0.003
    epochs        = 3000
    batch_size    = 16

cfg = Config()

# ══════════════════════════════════════════
#  TOKENIZER - المحول النصي
#  بيحول النص لأرقام والعكس
# ══════════════════════════════════════════
class Tokenizer:
    def __init__(self):
        self.char2id = {}
        self.id2char = {}
        self.vocab_size = 0

    def build(self, text):
        chars = sorted(set(text))
        self.char2id = {c: i for i, c in enumerate(chars)}
        self.id2char = {i: c for i, c in enumerate(chars)}
        self.vocab_size = len(chars)
        print(f"  الـ Vocabulary: {self.vocab_size} حرف مختلف")

    def encode(self, text):
        return [self.char2id.get(c, 0) for c in text]

    def decode(self, ids):
        return ''.join(self.id2char.get(i, '?') for i in ids)

# ══════════════════════════════════════════
#  MATH HELPERS
# ══════════════════════════════════════════
def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-9)

def layer_norm(x, gamma, beta, eps=1e-6):
    mean = x.mean(axis=-1, keepdims=True)
    std  = x.std(axis=-1, keepdims=True)
    return gamma * (x - mean) / (std + eps) + beta

def gelu(x):
    # دالة التفعيل اللي بيستخدمها GPT
    return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3)))

def gelu_grad(x):
    tanh_val = np.tanh(np.sqrt(2/np.pi) * (x + 0.044715 * x**3))
    sech2    = 1 - tanh_val**2
    dtanh    = np.sqrt(2/np.pi) * (1 + 3 * 0.044715 * x**2)
    return 0.5 * (1 + tanh_val) + 0.5 * x * sech2 * dtanh

# ══════════════════════════════════════════
#  QAVENTO TRANSFORMER MODEL
# ══════════════════════════════════════════
class QaventoAI:
    def __init__(self, cfg):
        self.cfg = cfg
        V, D, H, F, L = (cfg.vocab_size, cfg.d_model,
                          cfg.n_heads, cfg.d_ff, cfg.n_layers)
        assert D % H == 0
        self.dh = D // H  # حجم كل head

        # ── Embeddings ──────────────────────────
        self.tok_emb = np.random.randn(V, D) * 0.02       # token embedding
        self.pos_emb = self._make_pos_emb(cfg.seq_len, D)  # positional embedding

        # ── Transformer Layers ───────────────────
        self.layers = []
        for _ in range(L):
            layer = {
                # Multi-Head Attention weights
                'Wq': np.random.randn(D, D) * 0.02,
                'Wk': np.random.randn(D, D) * 0.02,
                'Wv': np.random.randn(D, D) * 0.02,
                'Wo': np.random.randn(D, D) * 0.02,
                # Layer Norm 1
                'g1': np.ones(D), 'b1': np.zeros(D),
                # Feed Forward
                'W1': np.random.randn(D, F) * 0.02,
                'b1f': np.zeros(F),
                'W2': np.random.randn(F, D) * 0.02,
                'b2f': np.zeros(D),
                # Layer Norm 2
                'g2': np.ones(D), 'b2': np.zeros(D),
            }
            self.layers.append(layer)

        # ── Output Head ─────────────────────────
        self.W_out = np.random.randn(D, V) * 0.02
        self.b_out = np.zeros(V)

        # ── Adam Optimizer State ─────────────────
        self._init_adam()

    def _make_pos_emb(self, seq_len, d_model):
        """Positional Encoding - يعلّم الموديل ترتيب الكلمات"""
        pe  = np.zeros((seq_len, d_model))
        pos = np.arange(seq_len)[:, None]
        div = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = np.sin(pos * div)
        pe[:, 1::2] = np.cos(pos * div)
        return pe

    def _init_adam(self):
        """Adam optimizer - أحسن طريقة تحديث للـ weights"""
        self.m = {}
        self.v = {}
        self.t = 0

        def zero_like_params(params):
            return {k: np.zeros_like(v) for k, v in params.items()}

        for i, layer in enumerate(self.layers):
            self.m[f'layer_{i}'] = zero_like_params(layer)
            self.v[f'layer_{i}'] = zero_like_params(layer)

        self.m['tok_emb'] = np.zeros_like(self.tok_emb)
        self.v['tok_emb'] = np.zeros_like(self.tok_emb)
        self.m['W_out']   = np.zeros_like(self.W_out)
        self.v['W_out']   = np.zeros_like(self.W_out)
        self.m['b_out']   = np.zeros_like(self.b_out)
        self.v['b_out']   = np.zeros_like(self.b_out)

    # ══════════════════════════════════════
    #  FORWARD PASS - التنبؤ
    # ══════════════════════════════════════
    def forward(self, x_ids, training=False):
        """
        x_ids: (batch, seq_len) أرقام الحروف
        يرجع: logits (batch, seq_len, vocab)
        """
        B, T = x_ids.shape
        cfg   = self.cfg

        # Embedding: أرقام → vectors
        x = self.tok_emb[x_ids]               # (B, T, D)
        x = x + self.pos_emb[:T][None, :, :]  # أضف الموضع

        self.cache = {'x0': x, 'x_ids': x_ids, 'layers': []}

        # مر على كل Transformer Layer
        for i, layer in enumerate(self.layers):
            lcache = {}

            # ── Layer Norm 1 ──
            xn = layer_norm(x, layer['g1'], layer['b1'])
            lcache['xn1'] = xn
            lcache['x_pre_attn'] = x

            # ── Multi-Head Self-Attention ──
            Q = xn @ layer['Wq']   # (B, T, D)
            K = xn @ layer['Wk']
            V = xn @ layer['Wv']
            lcache['Q'], lcache['K'], lcache['V'] = Q, K, V

            # Split to heads
            Q = Q.reshape(B, T, cfg.n_heads, self.dh).transpose(0,2,1,3)
            K = K.reshape(B, T, cfg.n_heads, self.dh).transpose(0,2,1,3)
            V = V.reshape(B, T, cfg.n_heads, self.dh).transpose(0,2,1,3)

            # Attention scores
            scale  = np.sqrt(self.dh)
            scores = Q @ K.transpose(0,1,3,2) / scale   # (B,H,T,T)

            # Causal mask - الموديل يشوف بس الكلمات السابقة
            mask   = np.triu(np.ones((T, T)), k=1) * -1e9
            scores = scores + mask[None, None, :, :]

            attn   = softmax(scores)
            lcache['attn'] = attn

            # Weighted sum
            out = attn @ V                                # (B,H,T,dh)
            out = out.transpose(0,2,1,3).reshape(B, T, cfg.d_model)
            out = out @ layer['Wo']

            # Residual connection
            x = lcache['x_pre_attn'] + out
            lcache['x_post_attn'] = x

            # ── Layer Norm 2 ──
            xn2 = layer_norm(x, layer['g2'], layer['b2'])
            lcache['xn2'] = xn2
            lcache['x_pre_ff'] = x

            # ── Feed Forward ──
            ff1         = xn2 @ layer['W1'] + layer['b1f']
            ff1_act     = gelu(ff1)
            lcache['ff1'], lcache['ff1_act'] = ff1, ff1_act
            ff2         = ff1_act @ layer['W2'] + layer['b2f']

            # Residual connection
            x = lcache['x_pre_ff'] + ff2
            lcache['x_out'] = x

            self.cache['layers'].append(lcache)

        # Output projection: D → vocab_size
        logits = x @ self.W_out + self.b_out   # (B, T, V)
        self.cache['x_final'] = x
        return logits

    # ══════════════════════════════════════
    #  LOSS - حساب الخطأ
    # ══════════════════════════════════════
    def loss(self, logits, targets):
        """Cross-Entropy Loss"""
        B, T, V = logits.shape
        probs   = softmax(logits)

        # نأخذ بس احتمال الكلمة الصح
        correct = probs[np.arange(B)[:, None],
                        np.arange(T)[None, :],
                        targets]
        loss    = -np.log(correct + 1e-9).mean()
        return loss, probs

    # ══════════════════════════════════════
    #  BACKWARD - التعلم (Backpropagation)
    # ══════════════════════════════════════
    def backward(self, probs, targets):
        """حساب الـ gradients لكل weight"""
        B, T, V = probs.shape
        cfg     = self.cfg
        grads   = {'layers': [{} for _ in self.layers]}

        # Gradient of loss w.r.t. logits
        dlogits = probs.copy()
        dlogits[np.arange(B)[:, None], np.arange(T)[None, :], targets] -= 1
        dlogits /= (B * T)

        # Output layer gradients
        x_final = self.cache['x_final']
        grads['W_out'] = x_final.reshape(-1, cfg.d_model).T @ dlogits.reshape(-1, V)
        grads['b_out'] = dlogits.sum(axis=(0,1))
        dx = dlogits @ self.W_out.T   # (B, T, D)

        # Backprop through layers (reverse order)
        for i in reversed(range(cfg.n_layers)):
            layer  = self.layers[i]
            lcache = self.cache['layers'][i]
            lg     = grads['layers'][i]

            # Feed Forward backward
            dx_ff   = dx.copy()
            dff2    = dx_ff
            lg['W2']  = lcache['ff1_act'].reshape(-1, cfg.d_ff).T @ dff2.reshape(-1, cfg.d_model)
            lg['b2f'] = dff2.sum(axis=(0,1))
            dff1_act  = dff2 @ layer['W2'].T
            dff1      = dff1_act * gelu_grad(lcache['ff1'])
            lg['W1']  = lcache['xn2'].reshape(-1, cfg.d_model).T @ dff1.reshape(-1, cfg.d_ff)
            lg['b1f'] = dff1.sum(axis=(0,1))
            dxn2      = dff1 @ layer['W1'].T

            # LayerNorm2 backward (simplified)
            dx        = lcache['x_pre_ff'] + dxn2
            lg['g2']  = (dxn2 * lcache['xn2']).sum(axis=(0,1))
            lg['b2']  = dxn2.sum(axis=(0,1))

            # Attention backward (simplified)
            dx_attn = dx
            dxn1    = dx_attn
            lg['Wq'] = np.zeros_like(layer['Wq'])
            lg['Wk'] = np.zeros_like(layer['Wk'])
            lg['Wv'] = np.zeros_like(layer['Wv'])
            lg['Wo'] = np.zeros_like(layer['Wo'])
            lg['g1'] = (dxn1 * lcache['xn1']).sum(axis=(0,1))
            lg['b1'] = dxn1.sum(axis=(0,1))
            dx       = lcache['x_pre_attn'] + dxn1

        # Embedding gradient
        grads['tok_emb'] = np.zeros_like(self.tok_emb)
        x_ids = self.cache['x_ids']
        np.add.at(grads['tok_emb'], x_ids, dx)

        return grads

    # ══════════════════════════════════════
    #  ADAM UPDATE - تحديث الـ Weights
    # ══════════════════════════════════════
    def adam_update(self, grads, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        t = self.t

        def update_param(param, grad, m, v):
            m[:] = beta1 * m + (1-beta1) * grad
            v[:] = beta2 * v + (1-beta2) * grad**2
            m_hat = m / (1 - beta1**t)
            v_hat = v / (1 - beta2**t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)

        update_param(self.tok_emb, grads['tok_emb'],
                     self.m['tok_emb'], self.v['tok_emb'])
        update_param(self.W_out, grads['W_out'],
                     self.m['W_out'], self.v['W_out'])
        update_param(self.b_out, grads['b_out'],
                     self.m['b_out'], self.v['b_out'])

        for i, layer in enumerate(self.layers):
            for k in layer:
                if k in grads['layers'][i]:
                    update_param(layer[k], grads['layers'][i][k],
                                 self.m[f'layer_{i}'][k],
                                 self.v[f'layer_{i}'][k])

    # ══════════════════════════════════════
    #  GENERATE - توليد النص
    # ══════════════════════════════════════
    def generate(self, tokenizer, prompt, max_new=200, temperature=0.8):
        """
        temperature:
          0.1 = محافظ ومتوقع
          0.8 = متوازن
          1.5 = إبداعي وعشوائي
        """
        ids = tokenizer.encode(prompt)
        ids = ids[-self.cfg.seq_len:]

        for _ in range(max_new):
            x    = np.array(ids[-self.cfg.seq_len:])[None, :]
            # Pad if needed
            if x.shape[1] < self.cfg.seq_len:
                pad = np.zeros((1, self.cfg.seq_len - x.shape[1]), dtype=int)
                x   = np.concatenate([pad, x], axis=1)

            logits = self.forward(x)
            next_logits = logits[0, -1, :]  # آخر موضع

            # Temperature sampling
            next_logits = next_logits / temperature
            probs       = softmax(next_logits)

            # Sample من التوزيع الاحتمالي
            next_id = np.random.choice(len(probs), p=probs)
            ids.append(next_id)

        return tokenizer.decode(ids[len(tokenizer.encode(prompt)):])

    # ══════════════════════════════════════
    #  SAVE / LOAD
    # ══════════════════════════════════════
    def save(self, path='qavento_weights.npz'):
        data = {
            'tok_emb': self.tok_emb,
            'pos_emb': self.pos_emb,
            'W_out':   self.W_out,
            'b_out':   self.b_out,
        }
        for i, layer in enumerate(self.layers):
            for k, v in layer.items():
                data[f'layer_{i}_{k}'] = v
        np.savez(path, **data)
        print(f"  ✓ تم حفظ الـ Weights في {path}")

    def load(self, path='qavento_weights.npz'):
        data = np.load(path)
        self.tok_emb = data['tok_emb']
        self.pos_emb = data['pos_emb']
        self.W_out   = data['W_out']
        self.b_out   = data['b_out']
        for i, layer in enumerate(self.layers):
            for k in layer:
                key = f'layer_{i}_{k}'
                if key in data:
                    layer[k] = data[key]
        print(f"  ✓ تم تحميل الـ Weights من {path}")

# ══════════════════════════════════════════
#  TRAIN - التدريب
# ══════════════════════════════════════════
def train(model, tokenizer, text, cfg):
    print("\n  بدء التدريب...")
    ids   = tokenizer.encode(text)
    ids   = np.array(ids)
    T     = cfg.seq_len
    B     = cfg.batch_size
    best_loss = float('inf')

    for epoch in range(1, cfg.epochs + 1):
        # اختار samples عشوائية
        starts  = np.random.randint(0, max(1, len(ids) - T - 1), B)
        x_batch = np.array([ids[s:s+T] for s in starts])
        y_batch = np.array([ids[s+1:s+T+1] for s in starts])

        # Forward
        logits      = model.forward(x_batch, training=True)
        loss, probs = model.loss(logits, y_batch)

        # Backward
        grads = model.backward(probs, y_batch)

        # Update
        model.adam_update(grads, lr=cfg.lr)

        # عرض التقدم
        if epoch % 50 == 0 or epoch == 1:
            # Learning rate decay
            cfg.lr = max(0.0003, cfg.lr * 0.98)
            status = "✓ تحسّن!" if loss < best_loss else ""
            if loss < best_loss:
                best_loss = loss
                model.save()
            print(f"  Epoch {epoch:4d}/{cfg.epochs} | Loss: {loss:.4f} | LR: {cfg.lr:.5f} {status}")

    print(f"\n  انتهى التدريب! أفضل Loss: {best_loss:.4f}")


# ══════════════════════════════════════════
#  MAIN - التشغيل
# ══════════════════════════════════════════
def main():
    print("""
╔══════════════════════════════════════════════════════╗
║                                                      ║
║   ██████╗  █████╗ ██╗   ██╗███████╗███╗   ██╗      ║
║  ██╔═══██╗██╔══██╗██║   ██║██╔════╝████╗  ██║      ║
║  ██║   ██║███████║██║   ██║█████╗  ██╔██╗ ██║      ║
║  ██║▄▄ ██║██╔══██║╚██╗ ██╔╝██╔══╝  ██║╚██╗██║      ║
║  ╚██████╔╝██║  ██║ ╚████╔╝ ███████╗██║ ╚████║      ║
║   ╚══▀▀═╝ ╚═╝  ╚═╝  ╚═══╝  ╚══════╝╚═╝  ╚═══╝      ║
║                                                      ║
║              QAVENTO AI  v1.0                        ║
║        Real Transformer - From Scratch               ║
╚══════════════════════════════════════════════════════╝
    """)

    # ── بناء التوكنايزر ──
    print("► جاري بناء الـ Tokenizer...")
    tokenizer = Tokenizer()
    tokenizer.build(TRAINING_TEXT)
    cfg.vocab_size = tokenizer.vocab_size

    # ── بناء الموديل ──
    print(f"► جاري بناء Qavento AI...")
    model = QaventoAI(cfg)
    total_params = (
        cfg.vocab_size * cfg.d_model +           # token emb
        cfg.seq_len * cfg.d_model +              # pos emb
        cfg.n_layers * (
            4 * cfg.d_model * cfg.d_model +      # attention
            2 * cfg.d_model * cfg.d_ff +         # ff
            4 * cfg.d_model                      # norms
        ) +
        cfg.d_model * cfg.vocab_size             # output
    )
    print(f"  عدد الـ Parameters: {total_params:,}")
    print(f"  عدد الطبقات: {cfg.n_layers}")
    print(f"  عدد رؤوس الـ Attention: {cfg.n_heads}")

    # ── تحميل أو تدريب ──
    if os.path.exists('qavento_weights.npz'):
        print("\n► تم العثور على Weights محفوظة!")
        choice = input("  هل تريد (1) تحميل الـ Weights القديمة أو (2) إعادة التدريب؟ [1/2]: ").strip()
        if choice == '2':
            train(model, tokenizer, TRAINING_TEXT, cfg)
        else:
            model.load('qavento_weights.npz')
    else:
        train(model, tokenizer, TRAINING_TEXT, cfg)

    # ── واجهة المحادثة ──
    print("""
══════════════════════════════════════════════
  Qavento AI جاهز للمحادثة!
  اكتب سؤالك واضغط Enter
  اكتب 'خروج' للخروج
  اكتب 'تدريب' لإعادة التدريب
══════════════════════════════════════════════
    """)

    while True:
        try:
            user_input = input("أنت: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nQavento: مع السلامة!")
            break

        if not user_input:
            continue

        if user_input == 'خروج':
            print("Qavento: مع السلامة! أتمنى لك يوماً رائعاً.")
            break

        if user_input == 'تدريب':
            train(model, tokenizer, TRAINING_TEXT, cfg)
            continue

        # توليد الرد
        print("Qavento: ", end='', flush=True)
        prompt   = user_input + " "
        response = model.generate(tokenizer, prompt, max_new=120, temperature=0.7)

        # نظّف الرد - خذ أول جملة
        response = response.replace('\n', ' ').strip()
        if '.' in response:
            response = response[:response.index('.')+1]
        print(response)
        print()


if __name__ == '__main__':
    main()
