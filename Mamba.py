import torch
import math

class Selective_SSM(torch.nn.Module):
    def __init__(self, d_model, d_state):
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state

        self.A = torch.nn.Parameter( -torch.exp(torch.randn(d_model, d_state)) )
        self.W_B = torch.nn.Linear(d_model, d_state)
        self.W_C = torch.nn.Linear(d_model, d_state)
        self.W_delta = torch.nn.Linear(d_model, d_model)

        self.init_state = torch.nn.Parameter(torch.randn(d_model, d_state))

        self.hidden_state = None

    def forward(self, x):
        B = self.W_B(x)
        C = self.W_C(x)
        delta = torch.nn.functional.softplus(self.W_delta(x))

        A_bar, B_bar = self.discretize(self.A, B, delta)

        u = B_bar * x.unsqueeze(-1)

        cum_A, cum_u = self.parallel_scan(A_bar, u)

        h0 = self.init_state.view(1, 1, self.d_model, self.d_state)
        state = cum_u + cum_A * h0
        
        C = C.unsqueeze(2)
        
        output = (state * C).sum(dim = -1)
        return output

    
    def discretize(self, A, B, delta):
        delta = delta.unsqueeze(-1)
        A = A.view(1, 1, self.d_model, self.d_state)
        B = B.unsqueeze(2)

        # ZOH Discretization
        A_bar = torch.exp(delta * A)
        B_bar = ( (A_bar - 1) / (A * delta + 1e-6) ) * (delta * B)
        
        return A_bar, B_bar
    
    def parallel_scan(self, a, b):
        batch, seq, d, n = a.shape
        
        current_a = a.clone()
        current_b = b.clone()
        
        steps = int(math.log2(seq))
        
        for i in range(steps):
            distance = 2**i
            
            a_prev = current_a[:, :-distance]
            b_prev = current_b[:, :-distance]
            
            a_curr = current_a[:, distance:]
            b_curr = current_b[:, distance:]
            
            a_next = a_curr * a_prev
            b_next = a_curr * b_prev + b_curr
            
            current_a = torch.cat([current_a[:, :distance], a_next], dim=1)
            current_b = torch.cat([current_b[:, :distance], b_next], dim=1)
            
        if seq > 1:
            num_steps = math.ceil(math.log2(seq))
            for i in range(steps, num_steps):
                distance = 2**i
                if distance >= seq: break
                
                a_prev = current_a[:, :-distance]
                b_prev = current_b[:, :-distance]
                a_curr = current_a[:, distance:]
                b_curr = current_b[:, distance:]
                
                a_next = a_curr * a_prev
                b_next = a_curr * b_prev + b_curr
                
                current_a = torch.cat([current_a[:, :distance], a_next], dim=1)
                current_b = torch.cat([current_b[:, :distance], b_next], dim=1)

        return current_a, current_b
    
    def step(self, x, restart=False):
        batch_size = x.shape[0]

        if restart or self.hidden_state is None or self.hidden_state.shape[0] != batch_size:
            self.hidden_state = self.init_state.repeat(batch_size, 1, 1)

        x_seq = x.unsqueeze(1)

        B = self.W_B(x_seq)
        C = self.W_C(x_seq)
        delta = torch.nn.functional.softplus(self.W_delta(x_seq))

        A_bar, B_bar = self.discretize(self.A, B, delta)
        A_bar = A_bar.squeeze(1)
        B_bar = B_bar.squeeze(1) 

        u = B_bar * x.unsqueeze(-1)

        self.hidden_state = A_bar * self.hidden_state + u        
        output = (self.hidden_state * C).sum(dim=-1)
        
        return output

class Mamba_block(torch.nn.Module):
    def __init__(self, d_in, d_model, d_state, d_conv):
        super().__init__()

        self.d_in = d_in
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv

        self.ssm_project = torch.nn.Linear(d_in, d_model, bias = False)
        self.gating_project = torch.nn.Linear(d_in, d_model, bias = False)

        self.conv = torch.nn.Conv1d(in_channels = d_model, out_channels = d_model, kernel_size = d_conv, bias = True, groups = d_model, padding = d_conv-1)
        self.activation = torch.nn.SiLU()

        self.ssm = Selective_SSM(d_model, d_state)

        self.out_project = torch.nn.Linear(d_model, d_in, bias = False)

        self.conv_state = None

    def forward(self, x):
        batch, seq, d = x.shape

        ssm_in = self.ssm_project(x)
        gate = self.gating_project(x)

        x_conv = self.conv(ssm_in.permute(0, 2, 1))
        x_conv = x_conv[:, :, :seq]
        x_conv = self.activation(x_conv).permute(0, 2, 1)

        x_ssm = self.ssm(x_conv)
        gate = self.activation(gate)

        y = x_ssm * gate

        output = self.out_project(y)

        return output
    
    def step(self, x, restart = False):
        batch, d = x.shape

        if restart or self.conv_state is None:
            self.conv_state = torch.zeros(batch, self.d_model, self.d_conv, device=x.device)

        ssm_in = self.ssm_project(x)
        gate = self.gating_project(x)

        self.conv_state = torch.roll(self.conv_state, shifts=-1, dims=-1)
        self.conv_state[:, :, -1] = ssm_in
        
        conv_weight = self.conv.weight.squeeze(1)
        bias = self.conv.bias
        
        x_conv = (self.conv_state * conv_weight).sum(dim=-1) + bias

        x_ssm = self.ssm.step(x_conv)
        gate = self.activation(gate)

        y = x_ssm * gate

        output = self.out_project(y)

        return output


class RMSNorm(torch.nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = torch.nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return output * self.weight
    

class Mamba(torch.nn.Module):
    def __init__(self, vocab_size, n_layers, d_model, d_state, d_conv):
        super().__init__()

        self.d_model = d_model
        self.d_state = d_state
        self.n_layers = n_layers
        self.vocab_size = vocab_size

        self.embedding = torch.nn.Embedding(vocab_size, d_model)

        self.layers = torch.nn.ModuleList([Mamba_block(d_model, d_model, d_state, d_conv) for i in range(n_layers)])
        self.norms = torch.nn.ModuleList([RMSNorm(d_model) for i in range(n_layers)])

        self.norm_final = RMSNorm(d_model)
        self.lm_head = torch.nn.Linear(d_model, vocab_size)
        self.lm_head.weight = self.embedding.weight

    def forward(self, tokens):
        x = self.embedding(tokens)

        for i in range(self.n_layers):
            layer = self.layers[i]
            norm = self.norms[i]

            x = x + layer(norm(x))

        x = self.norm_final(x)
        logits = self.lm_head(x)

        return logits
    
    def step(self, tokens, restart = False):
        x = self.embedding(tokens)

        for i in range(self.n_layers):
            layer = self.layers[i]
            norm = self.norms[i]

            x = x + layer.step(norm(x), restart = restart)

        x = self.norm_final(x)
        logits = self.lm_head(x)

        return logits
    
    def generate(self, input_ids, max_new_tokens=20, temperature=1.0, top_k=25):        
        batch, seq = input_ids.shape
        
        # Prefill / Warmup
        current_token = input_ids[:, 0]
        output_logits = self.step(current_token, restart=True)
        
        for i in range(1, seq):
            current_token = input_ids[:, i]
            output_logits = self.step(current_token, restart=False)
            
        generated = []
        
        def sample_next(logits, temp, top_k):
            # Apply temperature: Higher temp = more random, Lower = more deterministic
            logits = logits / temp
            
            # Top-K filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # Convert logits to probabilities
            probs = torch.nn.functional.softmax(logits, dim=-1)
            
            # Sample from the distribution
            next_token = torch.multinomial(probs, num_samples=1)
            return next_token.squeeze(1)

        # First new token
        next_token = sample_next(output_logits, temperature, top_k)
        generated.append(next_token)
        
        # Generation loop
        for _ in range(max_new_tokens - 1):
            output_logits = self.step(next_token, restart=False)
            next_token = sample_next(output_logits, temperature, top_k)
            generated.append(next_token)
            
        return torch.cat([input_ids, torch.stack(generated, dim=1)], dim=1)

