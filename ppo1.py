import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

def mlp(sizes, act=nn.Tanh):
    layers=[]
    for i in range(len(sizes)-1):
        layers.append(nn.Linear(sizes[i], sizes[i+1]))
        if i < len(sizes)-2:
            layers.append(act())
    return nn.Sequential(*layers)

env = gym.make("CartPole-v1")
obs_dim = env.observation_space.shape[0] #4
n_acts = env.action_space.n #2 logits

pi_network = mlp([obs_dim, 64, 64, n_acts])
v_network = mlp([obs_dim, 64, 64, 1])

pi_opt = torch.optim.Adam(pi_network.parameters(), lr=3e-4)
v_opt = torch.optim.Adam(v_network.parameters(), lr=1e-3)

gamma = 0.99
lamb=0.97
steps_per_epoch=4000
train_v_iters=80

def discount_cumsum(x, d):
    out = np.zeros(len(x), dtype=np.float32)
    run=0
    for t in reversed(range(len(x))):
        run = x[t]+d*run 
        out[t] = run
    return out

for epoch in range(50): #200,000
    obs_b, act_b, adv_b, ret_b = [],[],[],[]
    ep_obs, ep_rews, ep_vals = [],[],[]
    ep_rets = []
    obs, _ = env.reset()

    for t in range(steps_per_epoch):
        o_t=torch.as_tensor(obs, dtype=torch.float32)
        
        with torch.no_grad():
            a=Categorical(logits=pi_network(o_t)).sample().item()
            v=v_network(o_t).item()
        
        o2, r, terminated, truncated, _ =env.step(a)
        ep_obs.append(obs)
        ep_rews.append(r)
        ep_vals.append(v)
        act_b.append(a)
        
        obs = o2
        epoch_end = t == steps_per_epoch-1
        
        if terminated or truncated or epoch_end:
            if terminated:
                last_v = 0
            else: #bootstrapping
                with torch.no_grad():
                    last_v = v_network(torch.as_tensor(obs, dtype=torch.float32)).item()
                
            rewards = np.array(ep_rews+[last_v])
            values = np.array(ep_vals+[last_v])
            
            deltas=rewards[:-1]+gamma*values[1:]-values[:-1]
            adv_b += list(discount_cumsum(deltas, gamma*lamb))
            ret_b += list(discount_cumsum(rewards, gamma)[:-1])
            obs_b += ep_obs
            
            if terminated or truncated:
                ep_rets.append(sum(ep_rews))
            obs, _ = env.reset() 
            ep_obs, ep_rews, ep_vals=[],[],[]
    
    obs_t = torch.as_tensor(np.array(obs_b), dtype=torch.float32)
    act_t = torch.as_tensor(act_b, dtype=torch.int64)
    adv_t = torch.as_tensor(adv_b, dtype=torch.float32)
    ret_t = torch.as_tensor(ret_b, dtype=torch.float32)
              
    adv_t=(adv_t-adv_t.mean())/(adv_t.std()+1e-8)
    
    # obs_t.shape = [4000, 4]
    logp = Categorical(logits=pi_network(obs_t)).log_prob(act_t)
    pi_loss = -(logp*adv_t).mean() # either up/down +ve/-ve    # VANILLA POLICY GRADIENT OBJECTIVE
    pi_opt.zero_grad()
    
    pi_loss.backward() #back propagation
    pi_opt.step()
    
    for _ in range(train_v_iters):
        # MSE 
        v_loss = ((v_network(obs_t).squeeze(-1) - ret_t) **2).mean()
        v_opt.zero_grad()
        v_loss.backward()
        v_opt.step()
    
    print(epoch, np.mean(ep_rets))