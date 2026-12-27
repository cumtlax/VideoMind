<script setup lang="ts">
import { onMounted, ref, computed } from 'vue'
import { PanelLeft, LogOut, MessageSquare, Plus, Eye, EyeOff, Search, X } from 'lucide-vue-next'
import { api, clearToken, saveToken, type Conversation, type User } from './api'
import Studio from './Studio.vue'

const user = ref<User | null>(null),
  username = ref(''),
  password = ref(''),
  error = ref('')
const register = ref(false),
  busy = ref(false),
  show = ref(false),
  drawer = ref(false)
const chats = ref<Conversation[]>([]),
  current = ref(''),
  query = ref('')
const active = computed(() => chats.value.find((c) => c.id === current.value))
const matches = computed(() =>
  chats.value.filter((c) => c.title?.toLowerCase().includes(query.value.trim().toLowerCase())),
)
const creating = ref(false)
const title = ref('')
let epoch = 0

function toggleMode() {
  register.value = !register.value
  show.value = false
  error.value = ''
}
function logout(expired = false) {
  epoch++
  void api.logout().catch(() => {})
  clearToken()
  user.value = null
  chats.value = []
  current.value = query.value = title.value = password.value = ''
  show.value = drawer.value = register.value = false
  error.value = expired ? '登录已过期，请重新登录。' : ''
}
function fail(e: unknown) {
  if (user.value && (e as { status: number }).status === 401) return logout(true)
  error.value =
    e instanceof TypeError
      ? '无法连接服务，请检查后端是否已启动。'
      : e instanceof Error
        ? e.message
        : '请稍后再试。'
}
function open(id: string) {
  current.value = id
  drawer.value = false
  error.value = ''
}
async function create() {
  if (creating.value) return
  creating.value = true
  const key = epoch
  try {
    const c = await api.createConversation(title.value.trim() || '新会话')
    if (key !== epoch) return
    chats.value.unshift(c)
    query.value = title.value = ''
    open(c.id)
  } catch (e) {
    if (key === epoch) fail(e)
  } finally {
    creating.value = false
  }
}
async function enter(resume = false) {
  if (busy.value) return
  busy.value = true
  error.value = ''
  try {
    if (!resume) {
      const name = username.value.trim()
      if (register.value) await api.register(name, password.value)
      saveToken((await api.login(name, password.value)).access_token)
      password.value = ''
    }
    const [account, list] = await Promise.all([api.me(), api.conversations()])
    user.value = account
    chats.value = list
    if (list[0]) open(list[0].id)
  } catch (e) {
    if (resume && (e as { status: number }).status === 401) logout(true)
    else fail(e)
  } finally {
    busy.value = false
  }
}
onMounted(() => {
  if (localStorage.getItem('videomind.access_token')) void enter(true)
})
</script>

<template>
  <main v-if="!user" class="auth-page">
    <section class="login-box">
      <div class="poster">
        <strong class="wordmark"><span class="logo"></span>VideoMind</strong>
        <div class="poster-copy">
          <span>视频分析助手</span>
          <h1>从一段视频，<br />到一次深入对话。</h1>
        </div>
        <div class="timeline"><span>00:24</span><i></i><span>01:32</span></div>
      </div>
      <section class="auth-panel">
        <strong class="wordmark"><span class="logo"></span>VideoMind</strong>
        <h2>{{ register ? '创建账户' : '欢迎回来' }}</h2>
        <p>{{ register ? '注册后即可开始分析视频。' : '登录 VideoMind，继续你的对话。' }}</p>
        <form method="post" class="auth-form" @submit.prevent="enter()">
          <div class="field">
            <label for="username">用户名</label>
            <input
              id="username"
              v-model="username"
              name="username"
              autocomplete="username"
              autocorrect="off"
              autocapitalize="none"
              spellcheck="false"
              required
              minlength="3"
              maxlength="32"
              placeholder="输入用户名"
            />
            <small v-if="register">3–32 位，支持中文、英文、数字、下划线和短横线</small>
          </div>
          <div class="field">
            <label for="password">密码</label>
            <div class="password">
              <input
                id="password"
                v-model="password"
                name="password"
                :type="show ? 'text' : 'password'"
                :autocomplete="register ? 'new-password' : 'current-password'"
                minlength="10"
                maxlength="128"
                required
                placeholder="至少 10 个字符"
              />
              <button type="button" :aria-label="show ? '隐藏密码' : '显示密码'" @click="show = !show">
                <EyeOff v-if="show" /><Eye v-else />
              </button>
            </div>
          </div>
          <p v-if="error" role="alert">{{ error }}</p>
          <button class="primary" :disabled="busy">
            {{ busy ? '请稍候…' : register ? '注册并登录' : '登录' }}
          </button>
        </form>
        <p class="toggle">
          {{ register ? '已有账户？' : '还没有账户？'
          }}<button
            :disabled="busy"
            @click="toggleMode"
          >
            {{ register ? '返回登录' : '创建账户' }}
          </button>
        </p>
      </section>
    </section>
  </main>
  <main v-else class="workspace">
    <button v-if="drawer" class="shade" aria-label="收起侧栏" @click="drawer = false"></button>
    <aside :class="{ drawer }">
      <strong class="wordmark"
        ><span class="logo"></span>VideoMind<button
          class="mobile"
          aria-label="收起侧栏"
          @click="drawer = false"
        >
          <X /></button
      ></strong>
      <form class="new" @submit.prevent="create">
        <input v-model="title" aria-label="新会话标题" placeholder="新会话标题（可选）" maxlength="64" />
        <button class="primary" :disabled="creating"><Plus />新建会话</button>
      </form>
      <label class="filter"
        ><Search /><input v-model="query" placeholder="搜索会话" aria-label="搜索会话"
      /></label>
      <small>会话记录</small>
      <nav>
        <button v-for="c in matches" :key="c.id" :aria-current="c.id === current" @click="open(c.id)">
          <MessageSquare /><span>{{ c.title }}</span>
        </button>
        <small v-if="!matches.length">{{ query ? '没有匹配的会话' : '暂无会话' }}</small>
      </nav>
      <div class="profile">
        <b>{{ user.username[0] }}</b
        ><span>{{ user.username }}</span
        ><button aria-label="退出登录" title="退出登录" @click="logout()"><LogOut /></button>
      </div>
    </aside>
    <div class="desk">
      <header>
        <button class="mobile" aria-label="打开会话" @click="drawer = true"><PanelLeft /></button
        ><strong>{{ active?.title || 'VideoMind' }}</strong
        ><button class="mobile" aria-label="新建会话" @click="create"><Plus /></button>
      </header>
      <p v-if="error" role="alert">{{ error }}</p>
      <Studio v-if="active" :key="active.id" :cid="active.id" @expired="logout(true)" />
      <div v-else class="welcome">
        <span class="logo"></span>
        <h2>开始你的第一次对话</h2>
        <p>新建会话后，上传视频或粘贴链接。</p>
        <button class="primary" :disabled="creating" @click="create"><Plus />新建会话</button>
      </div>
    </div>
  </main>
</template>
