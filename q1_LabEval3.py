import numpy as np
import matplotlib.pyplot as plt

class GridWorld:
    def __init__(self, rows=4, cols=4, gamma=0.9, step_reward=-0.02, goal_reward=1.0):
        self.rows, self.cols = rows, cols
        self.gamma = gamma
        self.nS = rows * cols
        self.nA = 4
        self.step_reward = step_reward
        self.goal_reward = goal_reward
        self.start = (3, 0)
        self.goal = (0, 3)
        self.walls = {(1, 2)}

    def s2rc(self, s):
        return divmod(s, self.cols)

    def rc2s(self, r, c):
        return r * self.cols + c

    def reset(self):
        # ✅ Return flattened start state
        return self.rc2s(*self.start)

    def is_goal(self, s):
        return s == self.rc2s(*self.goal)

    def step(self, s, a):
        r, c = self.s2rc(s)
        r_next, c_next = r, c

        # Up, Right, Down, Left
        if a == 0: r_next -= 1
        elif a == 1: c_next += 1
        elif a == 2: r_next += 1
        elif a == 3: c_next -= 1

        # ✅ Boundary checks
        if not (0 <= r_next < self.rows and 0 <= c_next < self.cols):
            r_next, c_next = r, c

        # ✅ Wall check
        if (r_next, c_next) in self.walls:
            r_next, c_next = r, c

        s_next = self.rc2s(r_next, c_next)

        reward = self.goal_reward if self.is_goal(s_next) else self.step_reward
        done = self.is_goal(s_next)
        return s_next, reward, done


def epsilon_greedy(Q, s, epsilon):
    # ✅ Corrected exploration condition
    if np.random.rand() < epsilon:
        return np.random.randint(Q.shape[1])  # explore
    else:
        return np.argmax(Q[s])  # exploit


def sarsa(env, alpha=0.1, gamma=0.9, epsilon=0.1, episodes=300):
    Q = np.zeros((env.nS, env.nA))
    returns = []

    for ep in range(episodes):
        s = env.reset()
        a = epsilon_greedy(Q, s, epsilon)
        done, G = False, 0.0

        while not done:
            s_next, r, done = env.step(s, a)
            G += r

            # Choose next action
            if not done:
                a_next = epsilon_greedy(Q, s_next, epsilon)
                td_target = r + gamma * Q[s_next, a_next]
            else:
                a_next = None
                td_target = r  # ✅ No bootstrap at terminal

            # ✅ Correct incremental update
            Q[s, a] += alpha * (td_target - Q[s, a])

            s, a = s_next, a_next if a_next is not None else a

        returns.append(G)

    return Q, returns


if __name__ == "__main__":
    env = GridWorld()
    Q, returns = sarsa(env)

    # ✅ Smooth the returns to see learning clearly
    window = 10
    avg_returns = [np.mean(returns[i:i+window]) for i in range(0, len(returns)-window)]

    plt.plot(range(0, len(avg_returns)*window, window), avg_returns, marker='o')
    plt.title("SARSA 4x4 GridWorld (Corrected Version)")
    plt.xlabel("Episodes")
    plt.ylabel("Average Return")
    plt.grid(True)
    plt.show()

    print("Final Q-table:")
    print(np.round(Q, 2))
